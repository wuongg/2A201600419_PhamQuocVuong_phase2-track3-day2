"""
Context Window Management for Lab 17
Implements auto-trim when near limit with 4-level priority eviction
"""

from typing import List, Dict, Any, Optional
from enum import Enum
from datetime import datetime


class PriorityLevel(Enum):
    """4-level priority hierarchy for context eviction"""
    SYSTEM = 1
    RECENT_USER = 2
    RECENT_ASSISTANT = 3
    OLD_MESSAGES = 4


class Message:
    """Represents a message with priority metadata"""
    
    def __init__(self, role: str, content: str, timestamp: Optional[datetime] = None, 
                 priority: Optional[PriorityLevel] = None, metadata: Optional[Dict] = None):
        self.role = role
        self.content = content
        self.timestamp = timestamp or datetime.now()
        self.priority = priority or self._auto_assign_priority()
        self.metadata = metadata or {}
        self.token_count = self._estimate_tokens()
    
    def _auto_assign_priority(self) -> PriorityLevel:
        """Auto-assign priority based on role"""
        if self.role == "system":
            return PriorityLevel.SYSTEM
        elif self.role == "user":
            return PriorityLevel.RECENT_USER
        elif self.role == "assistant":
            return PriorityLevel.RECENT_ASSISTANT
        return PriorityLevel.OLD_MESSAGES
    
    def _estimate_tokens(self) -> int:
        """Estimate token count (rough approximation)"""
        return len(self.content) // 4
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "priority": self.priority.value,
            "metadata": self.metadata,
            "token_count": self.token_count
        }


class ContextWindowManager:
    """Manages context window with auto-trim and priority-based eviction"""
    
    def __init__(self, max_tokens: int = 4096, warning_threshold: float = 0.9):
        self.max_tokens = max_tokens
        self.warning_threshold = warning_threshold
        self.messages: List[Message] = []
        self.eviction_stats = {
            "total_evictions": 0,
            "by_priority": {level.value: 0 for level in PriorityLevel}
        }
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None, 
                    priority: Optional[PriorityLevel] = None) -> bool:
        """Add a message to context. Auto-trims if near limit."""
        message = Message(role, content, metadata=metadata, priority=priority)
        
        if self._should_trim():
            self._trim_context()
        
        self.messages.append(message)
        return True
    
    def _should_trim(self) -> bool:
        """Check if context is near limit"""
        current_tokens = self.get_total_tokens()
        return current_tokens >= (self.max_tokens * self.warning_threshold)
    
    def _trim_context(self) -> None:
        """Trim context using 4-level priority eviction"""
        while self._should_trim() and self.messages:
            lowest_priority = max(msg.priority for msg in self.messages)
            candidates = [msg for msg in self.messages if msg.priority == lowest_priority]
            
            if not candidates:
                break
            
            candidates.sort(key=lambda m: m.timestamp)
            to_evict = candidates[0]
            
            self.messages.remove(to_evict)
            self.eviction_stats["total_evictions"] += 1
            self.eviction_stats["by_priority"][to_evict.priority.value] += 1
    
    def get_total_tokens(self) -> int:
        """Get total token count of all messages"""
        return sum(msg.token_count for msg in self.messages)
    
    def get_messages(self, include_system: bool = True) -> List[Dict[str, Any]]:
        """Get all messages in context"""
        if include_system:
            return [msg.to_dict() for msg in self.messages]
        else:
            return [msg.to_dict() for msg in self.messages if msg.role != "system"]
    
    def get_context_for_api(self) -> List[Dict[str, str]]:
        """Get messages formatted for API call"""
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.messages
        ]
    
    def clear(self) -> None:
        """Clear all messages"""
        self.messages = []
        self.eviction_stats = {
            "total_evictions": 0,
            "by_priority": {level.value: 0 for level in PriorityLevel}
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get context statistics"""
        return {
            "total_messages": len(self.messages),
            "total_tokens": self.get_total_tokens(),
            "max_tokens": self.max_tokens,
            "utilization": self.get_total_tokens() / self.max_tokens,
            "eviction_stats": self.eviction_stats,
            "messages_by_priority": {
                level.value: sum(1 for m in self.messages if m.priority == level)
                for level in PriorityLevel
            }
        }
    
    def set_max_tokens(self, max_tokens: int) -> None:
        """Update max tokens and trim if necessary"""
        self.max_tokens = max_tokens
        if self._should_trim():
            self._trim_context()


class AdvancedContextManager(ContextWindowManager):
    """Enhanced context manager with importance scoring"""
    
    def __init__(self, max_tokens: int = 4096, warning_threshold: float = 0.9,
                 decay_hours: int = 24):
        super().__init__(max_tokens, warning_threshold)
        self.decay_hours = decay_hours
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None,
                    priority: Optional[PriorityLevel] = None, importance: float = 1.0) -> bool:
        """Add message with importance score"""
        message = Message(role, content, metadata=metadata, priority=priority)
        message.metadata["importance"] = importance
        message.metadata["original_priority"] = message.priority.value
        
        self._apply_priority_decay(message)
        
        if self._should_trim():
            self._trim_context_advanced()
        
        self.messages.append(message)
        return True
    
    def _apply_priority_decay(self, message: Message) -> None:
        """Apply time-based decay to message priority"""
        age_hours = (datetime.now() - message.timestamp).total_seconds() / 3600
        
        if age_hours > self.decay_hours and message.priority != PriorityLevel.SYSTEM:
            if message.priority == PriorityLevel.RECENT_USER:
                message.priority = PriorityLevel.OLD_MESSAGES
            elif message.priority == PriorityLevel.RECENT_ASSISTANT:
                message.priority = PriorityLevel.OLD_MESSAGES
    
    def _trim_context_advanced(self) -> None:
        """Advanced trimming considering both priority and importance"""
        while self._should_trim() and self.messages:
            scored_messages = []
            for msg in self.messages:
                if msg.priority == PriorityLevel.SYSTEM:
                    continue
                
                priority_score = msg.priority.value
                importance = msg.metadata.get("importance", 1.0)
                age_hours = (datetime.now() - msg.timestamp).total_seconds() / 3600
                
                eviction_score = priority_score - (importance * 0.5) + (age_hours / 48)
                scored_messages.append((eviction_score, msg))
            
            if not scored_messages:
                break
            
            scored_messages.sort(key=lambda x: x[0], reverse=True)
            to_evict = scored_messages[0][1]
            
            self.messages.remove(to_evict)
            self.eviction_stats["total_evictions"] += 1
            self.eviction_stats["by_priority"][to_evict.priority.value] += 1
    
    def get_token_budget_breakdown(self) -> Dict[str, Any]:
        """Get detailed token budget breakdown by priority level"""
        breakdown = {
            "total_tokens": self.get_total_tokens(),
            "max_tokens": self.max_tokens,
            "available_tokens": self.max_tokens - self.get_total_tokens(),
            "by_priority": {}
        }
        
        for level in PriorityLevel:
            messages = [m for m in self.messages if m.priority == level]
            breakdown["by_priority"][level.name] = {
                "count": len(messages),
                "tokens": sum(m.token_count for m in messages),
                "percentage": (sum(m.token_count for m in messages) / self.get_total_tokens() * 100) 
                              if self.get_total_tokens() > 0 else 0
            }
        
        return breakdown


def create_context_manager(max_tokens: int = 4096, advanced: bool = True) -> ContextWindowManager:
    """Factory function to create context manager"""
    if advanced:
        return AdvancedContextManager(max_tokens=max_tokens)
    return ContextWindowManager(max_tokens=max_tokens)
