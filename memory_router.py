"""
Memory Router for Lab 17
Selects appropriate memory type based on query intent
"""

from typing import Dict, Any, Optional, List
from enum import Enum
import re
from memory_backends import (
    MemoryBackend,
    ConversationBufferMemoryBackend,
    FileBasedMemoryBackend,
    JSONEpisodicLogBackend,
    SimpleSemanticMemoryBackend
)


class QueryIntent(Enum):
    """Enumeration of query intents"""
    USER_PREFERENCE = "user_preference"
    FACTUAL_RECALL = "factual_recall"
    EXPERIENCE_RECALL = "experience_recall"
    SEMANTIC_SEARCH = "semantic_search"


class MemoryRouter:
    """Routes queries to appropriate memory backend based on intent"""
    
    def __init__(self):
        self.backends: Dict[str, MemoryBackend] = {}
        self.intent_keywords = {
            QueryIntent.USER_PREFERENCE: [
                "i prefer", "i like", "i want", "my preference", "i'd like",
                "remember that", "keep in mind", "don't forget", "just told you",
                "recent"
            ],
            QueryIntent.FACTUAL_RECALL: [
                "what is", "tell me about", "define", "explain", "who is",
                "when was", "where is", "how many", "fact", "information"
            ],
            QueryIntent.EXPERIENCE_RECALL: [
                "remember when", "last time", "previously", "before", "past",
                "experience", "happened", "did you", "we discussed"
            ],
            QueryIntent.SEMANTIC_SEARCH: [
                "similar", "related", "like", "about", "context", "topic",
                "anything else", "more about", "find", "search"
            ]
        }
    
    def register_backend(self, name: str, backend: MemoryBackend) -> None:
        """Register a memory backend with a name"""
        self.backends[name] = backend
    
    def detect_intent(self, query: str) -> QueryIntent:
        """Detect the intent of a query using keyword matching"""
        query_lower = query.lower()
        scores = {}
        
        for intent, keywords in self.intent_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword.lower() in query_lower:
                    score += 1
            scores[intent] = score
        
        if all(score == 0 for score in scores.values()):
            return QueryIntent.SEMANTIC_SEARCH
        
        return max(scores, key=scores.get)
    
    def route_query(self, query: str, limit: Optional[int] = None) -> tuple[QueryIntent, List[Dict[str, Any]]]:
        """Route a query to the appropriate memory backend"""
        intent = self.detect_intent(query)
        
        backend_mapping = {
            QueryIntent.USER_PREFERENCE: "buffer",
            QueryIntent.FACTUAL_RECALL: "redis",
            QueryIntent.EXPERIENCE_RECALL: "json",
            QueryIntent.SEMANTIC_SEARCH: "chroma"
        }
        
        backend_name = backend_mapping.get(intent)
        
        if backend_name not in self.backends:
            if intent in [QueryIntent.SEMANTIC_SEARCH, QueryIntent.FACTUAL_RECALL]:
                backend_name = "json"
            else:
                raise ValueError(f"Backend '{backend_name}' not registered for intent {intent}")
        
        backend = self.backends[backend_name]
        
        if intent == QueryIntent.SEMANTIC_SEARCH and backend_name == "chroma":
            messages = backend.get_messages(limit=limit, query=query, n_results=limit or 5)
        else:
            messages = backend.get_messages(limit=limit)
        
        return intent, messages
    
    def add_message_to_all(self, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """Add a message to all registered backends"""
        for backend in self.backends.values():
            backend.add_message(role, content, metadata)
    
    def add_message_to_backend(self, backend_name: str, role: str, content: str, metadata: Optional[Dict] = None) -> None:
        """Add a message to a specific backend"""
        if backend_name not in self.backends:
            raise ValueError(f"Backend '{backend_name}' not registered")
        self.backends[backend_name].add_message(role, content, metadata)
    
    def get_backend_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all registered backends"""
        stats = {}
        for name, backend in self.backends.items():
            messages = backend.get_messages()
            stats[name] = {
                "message_count": len(messages),
                "token_count": backend.get_token_count(),
                "backend_type": type(backend).__name__
            }
        return stats
    
    def clear_all(self) -> None:
        """Clear all registered backends"""
        for backend in self.backends.values():
            backend.clear()


class IntelligentMemoryRouter(MemoryRouter):
    """Enhanced memory router with pattern matching"""
    
    def __init__(self):
        super().__init__()
        self.intent_patterns = {
            QueryIntent.USER_PREFERENCE: [
                r"i (prefer|like|want|would like)",
                r"(remember|keep|don't forget) (that|this)",
                r"just (told|said|mentioned)"
            ],
            QueryIntent.FACTUAL_RECALL: [
                r"(what|who|when|where|how) (is|are|was|were|did|do|does)",
                r"(tell|explain|define) (me|about)",
                r"\b(fact|information|data)\b"
            ],
            QueryIntent.EXPERIENCE_RECALL: [
                r"(remember|recall) (when|that|if)",
                r"(last|previous) (time|conversation)",
                r"(previously|before|earlier|past)",
                r"\b(experience|happened|discussed)\b"
            ],
            QueryIntent.SEMANTIC_SEARCH: [
                r"(similar|related|like) (to|this)",
                r"(find|search|look for)",
                r"(anything|more) (else|about)",
                r"\b(topic|context)\b"
            ]
        }
    
    def detect_intent(self, query: str) -> QueryIntent:
        """Enhanced intent detection using both keywords and regex patterns"""
        query_lower = query.lower()
        scores = {}
        
        for intent, keywords in self.intent_keywords.items():
            score = sum(1 for kw in keywords if kw.lower() in query_lower)
            scores[intent] = score
        
        for intent, patterns in self.intent_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    scores[intent] += 2
        
        if all(score == 0 for score in scores.values()):
            return QueryIntent.SEMANTIC_SEARCH
        
        return max(scores, key=scores.get)


def create_default_router() -> MemoryRouter:
    """Create a memory router with all backends initialized"""
    router = IntelligentMemoryRouter()
    
    router.register_backend("buffer", ConversationBufferMemoryBackend())
    router.register_backend("redis", FileBasedMemoryBackend())
    router.register_backend("json", JSONEpisodicLogBackend())
    router.register_backend("chroma", SimpleSemanticMemoryBackend())
    
    return router
