"""
LangGraph-based Multi-Memory Agent for Lab 17
Implements stateful agent with memory management using LangGraph
"""

import os
from typing import Dict, Any, List, Optional, TypedDict, Annotated
from dotenv import load_dotenv
from operator import add

load_dotenv()

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    # Create skeleton for testing without LangGraph
    class StateGraph:
        def __init__(self, state_type):
            self.state_type = state_type
            self.nodes = {}
            self.edges = {}
            self.entry_point = None
        
        def add_node(self, name, func):
            self.nodes[name] = func
        
        def add_edge(self, from_node, to_node):
            if from_node not in self.edges:
                self.edges[from_node] = []
            self.edges[from_node].append(to_node)
        
        def set_entry_point(self, name):
            self.entry_point = name
        
        def compile(self):
            return CompiledGraph(self.nodes, self.edges, self.entry_point)
    
    class CompiledGraph:
        def __init__(self, nodes, edges, entry_point):
            self.nodes = nodes
            self.edges = edges
            self.entry_point = entry_point
        
        def invoke(self, state):
            # Simple sequential execution
            current = self.entry_point
            while current:
                if current in self.nodes:
                    state = self.nodes[current](state)
                if current in self.edges:
                    next_nodes = self.edges[current]
                    if next_nodes:
                        current = next_nodes[0]
                        if len(next_nodes) > 1:
                            # Handle branching - take first path
                            pass
                    else:
                        current = None
                else:
                    current = None
            return state
    
    END = "END"


class AgentState(TypedDict):
    """State for the LangGraph agent"""
    messages: Annotated[List[Dict], add]
    memory_context: Optional[Dict[str, Any]]
    memory_backend: Optional[str]
    tokens_used: int
    relevance_score: float


class LangGraphMemoryAgent:
    """Multi-memory agent using LangGraph"""
    
    def __init__(self, use_memory: bool = False, model: str = "gpt-3.5-turbo"):
        self.use_memory = use_memory
        self.model = model
        
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI library not available. Install with: pip install openai")
        
        if not LANGGRAPH_AVAILABLE:
            raise ImportError("LangGraph library not available. Install with: pip install langgraph")
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.client = OpenAI(api_key=api_key)
        
        # Import memory components
        from memory_router import create_default_router
        from context_manager import create_context_manager
        
        self.memory_router = create_default_router() if use_memory else None
        self.context_manager = create_context_manager(max_tokens=4096) if use_memory else None
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("route_memory", self._route_memory_node)
        workflow.add_node("generate_response", self._generate_response_node)
        workflow.add_node("update_memory", self._update_memory_node)
        
        # Set entry point
        workflow.set_entry_point("route_memory")
        
        # Add edges
        workflow.add_edge("route_memory", "generate_response")
        workflow.add_edge("generate_response", "update_memory")
        workflow.add_edge("update_memory", END)
        
        return workflow.compile()
    
    def _route_memory_node(self, state: AgentState) -> AgentState:
        """Route query to appropriate memory backend"""
        if not self.use_memory or not self.memory_router:
            state["memory_context"] = []
            state["memory_backend"] = None
            return state
        
        last_message = state["messages"][-1]
        query = last_message["content"]
        
        intent, context = self.memory_router.route_query(query, limit=3)
        state["memory_context"] = context
        state["memory_backend"] = intent.value
        
        return state
    
    def _generate_response_node(self, state: AgentState) -> AgentState:
        """Generate response using OpenAI API"""
        last_message = state["messages"][-1]
        query = last_message["content"]
        
        # Build messages for API
        messages = [{"role": "system", "content": "You are a helpful assistant. Provide concise and relevant answers."}]
        
        # Add memory context if available
        if state["memory_context"]:
            context_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in state["memory_context"][-2:]])
            messages.append({
                "role": "system",
                "content": f"Previous context:\n{context_str}"
            })
        
        # Add user query
        messages.append({"role": "user", "content": query})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=300,
                temperature=0.7
            )
            
            assistant_message = response.choices[0].message.content
            state["tokens_used"] = response.usage.total_tokens
            
            # Add assistant response to messages
            state["messages"].append({"role": "assistant", "content": assistant_message})
            
            # Calculate relevance
            query_words = set(query.lower().split())
            response_words = set(assistant_message.lower().split())
            overlap = len(query_words & response_words)
            relevance = min(overlap / max(len(query_words), 1), 1.0)
            state["relevance_score"] = relevance
            
        except Exception as e:
            print(f"Error: {e}")
            assistant_message = "I apologize, but I encountered an error."
            state["tokens_used"] = 0
            state["relevance_score"] = 0.0
            state["messages"].append({"role": "assistant", "content": assistant_message})
        
        return state
    
    def _update_memory_node(self, state: AgentState) -> AgentState:
        """Update memory with the conversation turn with conflict handling"""
        if not self.use_memory:
            return state
        
        last_user_msg = None
        last_assistant_msg = None
        
        for msg in reversed(state["messages"]):
            if msg["role"] == "assistant" and last_assistant_msg is None:
                last_assistant_msg = msg
            elif msg["role"] == "user" and last_user_msg is None:
                last_user_msg = msg
        
        if last_user_msg and self.memory_router:
            self.memory_router.add_message_to_all("user", last_user_msg["content"])
            
            # Conflict handling: detect "correction" patterns
            user_content = last_user_msg["content"].lower()
            if "nhầm" in user_content or "sai" in user_content or "thực ra" in user_content:
                # This is a correction - extract the new fact
                if self.memory_router.backends.get("redis"):
                    from memory_backends import FileBasedMemoryBackend
                    redis_backend = self.memory_router.backends["redis"]
                    if isinstance(redis_backend, FileBasedMemoryBackend):
                        # Simple extraction: look for "dị ứng" pattern
                        if "dị ứng" in user_content:
                            # Extract allergy info
                            words = user_content.split()
                            for i, word in enumerate(words):
                                if word == "dị ứng" and i + 1 < len(words):
                                    allergy = words[i + 1]
                                    redis_backend.update_profile("allergy", allergy, overwrite=True)
        
        if last_assistant_msg and self.memory_router:
            self.memory_router.add_message_to_all("assistant", last_assistant_msg["content"])
        
        if self.context_manager:
            if last_user_msg:
                self.context_manager.add_message("user", last_user_msg["content"])
            if last_assistant_msg:
                self.context_manager.add_message("assistant", last_assistant_msg["content"])
        
        return state
    
    def generate_response(self, query: str) -> tuple[str, Dict[str, Any]]:
        """Generate response using LangGraph workflow"""
        # Initialize state
        initial_state: AgentState = {
            "messages": [{"role": "user", "content": query}],
            "memory_context": None,
            "memory_backend": None,
            "tokens_used": 0,
            "relevance_score": 0.0
        }
        
        # Run the graph
        final_state = self.graph.invoke(initial_state)
        
        # Extract response
        assistant_message = final_state["messages"][-1]["content"]
        
        metadata = {
            "tokens_used": final_state["tokens_used"],
            "memory_backend": final_state["memory_backend"],
            "context_retrieved": final_state["memory_context"] or []
        }
        
        return assistant_message, metadata
    
    def clear_memory(self) -> None:
        """Clear agent memory"""
        if self.memory_router:
            self.memory_router.clear_all()
        if self.context_manager:
            self.context_manager.clear()


class MockAgentWithLangGraph:
    """Mock agent using LangGraph for benchmarking"""
    
    def __init__(self, use_memory: bool = False, model: str = "gpt-3.5-turbo"):
        self.use_memory = use_memory
        self.model = model
        self.agent = LangGraphMemoryAgent(use_memory=use_memory, model=model)
    
    def generate_response(self, query: str) -> tuple[str, Dict[str, Any]]:
        """Generate response using LangGraph agent"""
        return self.agent.generate_response(query)
    
    def clear_memory(self) -> None:
        """Clear agent memory"""
        self.agent.clear_memory()
