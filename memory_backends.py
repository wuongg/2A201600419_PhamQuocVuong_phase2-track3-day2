"""
Memory Backends for Lab 17
Implements 4 memory backends using Python standard library
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import json
import os
from abc import ABC, abstractmethod
import pickle


class MemoryBackend(ABC):
    """Abstract base class for all memory backends"""
    
    @abstractmethod
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """Add a message to memory"""
        pass
    
    @abstractmethod
    def get_messages(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve messages from memory"""
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """Clear all messages from memory"""
        pass
    
    @abstractmethod
    def get_token_count(self) -> int:
        """Get approximate token count of stored messages"""
        pass


class ConversationBufferMemoryBackend(MemoryBackend):
    """Short-term memory using in-memory buffer"""
    
    def __init__(self):
        self.messages: List[Dict[str, Any]] = []
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """Add a message to buffer memory"""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        })
    
    def get_messages(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve messages from buffer"""
        if limit:
            return self.messages[-limit:]
        return self.messages
    
    def clear(self) -> None:
        """Clear buffer memory"""
        self.messages = []
    
    def get_token_count(self) -> int:
        """Estimate token count"""
        total_chars = sum(len(msg["content"]) for msg in self.messages)
        return total_chars // 4


class FileBasedMemoryBackend(MemoryBackend):
    """Long-term memory using file-based storage (Redis-like) with conflict handling"""
    
    def __init__(self, file_path: str = "file_memory.pkl"):
        self.file_path = file_path
        self.messages: List[Dict[str, Any]] = []
        self.profile: Dict[str, Any] = {}  # User profile for long-term facts
        self._load_from_disk()
    
    def _load_from_disk(self) -> None:
        """Load messages and profile from file"""
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, 'rb') as f:
                    data = pickle.load(f)
                    self.messages = data.get("messages", [])
                    self.profile = data.get("profile", {})
            except:
                self.messages = []
                self.profile = {}
    
    def _save_to_disk(self) -> None:
        """Save messages and profile to file"""
        with open(self.file_path, 'wb') as f:
            pickle.dump({"messages": self.messages, "profile": self.profile}, f)
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """Add a message to file-based memory"""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        })
        self._save_to_disk()
    
    def update_profile(self, key: str, value: Any, overwrite: bool = True) -> None:
        """
        Update user profile with conflict handling
        If overwrite=True, new value replaces old value
        If overwrite=False, only add if key doesn't exist
        """
        if overwrite or key not in self.profile:
            self.profile[key] = value
            self._save_to_disk()
    
    def get_profile(self, key: Optional[str] = None) -> Any:
        """Get profile value or entire profile"""
        if key:
            return self.profile.get(key)
        return self.profile
    
    def get_messages(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve messages from file"""
        if limit:
            return self.messages[-limit:]
        return self.messages
    
    def clear(self) -> None:
        """Clear all messages and profile"""
        self.messages = []
        self.profile = {}
        self._save_to_disk()
    
    def get_token_count(self) -> int:
        """Estimate token count"""
        total_chars = sum(len(msg["content"]) for msg in self.messages)
        return total_chars // 4


class JSONEpisodicLogBackend(MemoryBackend):
    """Episodic memory using JSON file storage"""
    
    def __init__(self, file_path: str = "episodic_memory.json"):
        self.file_path = file_path
        self.episodes: List[Dict[str, Any]] = []
        self._load_from_disk()
    
    def _load_from_disk(self) -> None:
        """Load episodes from JSON file"""
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, 'r', encoding='utf-8') as f:
                    self.episodes = json.load(f)
            except:
                self.episodes = []
    
    def _save_to_disk(self) -> None:
        """Save episodes to JSON file"""
        with open(self.file_path, 'w', encoding='utf-8') as f:
            json.dump(self.episodes, f, ensure_ascii=False, indent=2)
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """Add a message as an episode"""
        episode = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {},
            "episode_id": len(self.episodes)
        }
        self.episodes.append(episode)
        self._save_to_disk()
    
    def get_messages(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve episodes"""
        if limit:
            return self.episodes[-limit:]
        return self.episodes
    
    def clear(self) -> None:
        """Clear all episodes"""
        self.episodes = []
        self._save_to_disk()
    
    def get_token_count(self) -> int:
        """Estimate token count"""
        total_chars = sum(len(ep["content"]) for ep in self.episodes)
        return total_chars // 4


class SimpleSemanticMemoryBackend(MemoryBackend):
    """Semantic memory using simple keyword matching (Chroma-like)"""
    
    def __init__(self, file_path: str = "semantic_memory.json"):
        self.file_path = file_path
        self.messages: List[Dict[str, Any]] = []
        self._load_from_disk()
    
    def _load_from_disk(self) -> None:
        """Load messages from JSON file"""
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, 'r', encoding='utf-8') as f:
                    self.messages = json.load(f)
            except:
                self.messages = []
    
    def _save_to_disk(self) -> None:
        """Save messages to JSON file"""
        with open(self.file_path, 'w', encoding='utf-8') as f:
            json.dump(self.messages, f, ensure_ascii=False, indent=2)
    
    def add_message(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """Add a message with semantic keywords"""
        words = [w.lower() for w in content.split() if len(w) > 3]
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {},
            "keywords": list(set(words))
        }
        self.messages.append(message)
        self._save_to_disk()
    
    def get_messages(self, limit: Optional[int] = None, query: Optional[str] = None, n_results: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve messages. If query provided, do simple keyword search.
        Otherwise, return recent messages.
        """
        if query:
            query_words = set([w.lower() for w in query.split() if len(w) > 3])
            scored = []
            for msg in self.messages:
                msg_keywords = set(msg.get("keywords", []))
                overlap = len(query_words & msg_keywords)
                if overlap > 0:
                    scored.append((overlap, msg))
            
            scored.sort(key=lambda x: x[0], reverse=True)
            return [msg for score, msg in scored[:n_results]]
        else:
            if limit:
                return self.messages[-limit:]
            return self.messages
    
    def clear(self) -> None:
        """Clear all messages"""
        self.messages = []
        self._save_to_disk()
    
    def get_token_count(self) -> int:
        """Estimate token count"""
        total_chars = sum(len(msg["content"]) for msg in self.messages)
        return total_chars // 4


def create_memory_backend(backend_type: str, **kwargs) -> MemoryBackend:
    """Factory function to create memory backends"""
    backends = {
        "buffer": ConversationBufferMemoryBackend,
        "redis": FileBasedMemoryBackend,
        "json": JSONEpisodicLogBackend,
        "chroma": SimpleSemanticMemoryBackend
    }
    
    if backend_type not in backends:
        raise ValueError(f"Unknown backend type: {backend_type}. Available: {list(backends.keys())}")
    
    return backends[backend_type](**kwargs)
