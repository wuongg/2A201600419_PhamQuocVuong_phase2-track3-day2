"""
Benchmark System for Lab 17 using Real OpenAI API
Compares agents with/without memory across multi-turn conversations
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import json
import random
from langgraph_agent import MockAgentWithLangGraph


@dataclass
class ConversationTurn:
    """Represents a single turn in a conversation"""
    user_query: str
    agent_response: str
    memory_used: bool
    memory_backend: Optional[str] = None
    tokens_used: int = 0
    context_retrieved: List[Dict] = field(default_factory=list)
    relevance_score: float = 0.0


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run"""
    agent_type: str
    conversation_id: int
    turns: List[ConversationTurn] = field(default_factory=list)
    total_tokens: int = 0
    avg_relevance: float = 0.0
    context_utilization: float = 0.0
    memory_hit_rate: float = 0.0


class BenchmarkSystemReal:
    """System for running benchmarks on memory-enabled vs memory-less agents using real LLM"""
    
    def __init__(self, num_conversations: int = 5, turns_per_conversation: int = 3):
        self.num_conversations = num_conversations
        self.turns_per_conversation = turns_per_conversation
        self.results: List[BenchmarkResult] = []
        
        # Sample queries for benchmarking
        self.sample_queries = [
            "I prefer short and concise answers.",
            "What is the capital of France?",
            "Remember when we discussed machine learning?",
            "Tell me about similar topics to what we just covered.",
            "I like detailed explanations with examples.",
            "Who was the first person on the moon?",
            "Last time you mentioned something about AI.",
            "Find information related to our previous topic.",
            "Keep in mind that I'm a beginner.",
            "Explain how neural networks work."
        ]
    
    def calculate_relevance(self, query: str, response: str, context: List[Dict]) -> float:
        """Calculate relevance score (0.0 to 1.0)"""
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        
        overlap = len(query_words & response_words)
        relevance = min(overlap / max(len(query_words), 1), 1.0)
        
        if isinstance(context, list) and context:
            if "remember" in query.lower() or "recall" in query.lower():
                relevance += 0.2
        
        return min(relevance, 1.0)
    
    def run_conversation(self, agent: MockAgentWithLangGraph, conversation_id: int) -> BenchmarkResult:
        """Run a single conversation and return results"""
        result = BenchmarkResult(
            agent_type="with_memory" if agent.use_memory else "without_memory",
            conversation_id=conversation_id
        )
        
        queries = random.sample(self.sample_queries, 
                               min(self.turns_per_conversation, len(self.sample_queries)))
        
        for query in queries:
            print(f"    Query: {query[:50]}...")
            response, metadata = agent.generate_response(query)
            print(f"    Response: {response[:50]}...")
            
            relevance = self.calculate_relevance(
                query, 
                response, 
                metadata.get("context_retrieved", [])
            )
            
            turn = ConversationTurn(
                user_query=query,
                agent_response=response,
                memory_used=agent.use_memory,
                memory_backend=metadata.get("memory_backend"),
                tokens_used=metadata["tokens_used"],
                context_retrieved=metadata.get("context_retrieved", []),
                relevance_score=relevance
            )
            
            result.turns.append(turn)
            result.total_tokens += metadata["tokens_used"]
        
        result.avg_relevance = sum(t.relevance_score for t in result.turns) / len(result.turns)
        
        if agent.use_memory:
            context_hits = sum(1 for t in result.turns if t.context_retrieved)
            result.context_utilization = context_hits / len(result.turns)
            
            memory_hits = sum(1 for t in result.turns 
                            if t.memory_backend and t.relevance_score > 0.5)
            result.memory_hit_rate = memory_hits / len(result.turns)
        
        return result
    
    def run_benchmark(self) -> Dict[str, Any]:
        """Run full benchmark comparing agents with and without memory"""
        print(f"Running benchmark with {self.num_conversations} conversations...")
        print(f"Each conversation has {self.turns_per_conversation} turns\n")
        
        # Run benchmarks for agent with memory
        print("Testing agent WITH memory...")
        with_memory_results = []
        for i in range(self.num_conversations):
            print(f"  Conversation {i+1}/{self.num_conversations}:")
            agent = MockAgentWithLangGraph(use_memory=True)
            result = self.run_conversation(agent, i)
            with_memory_results.append(result)
            agent.clear_memory()
            print(f"  Completed. Tokens: {result.total_tokens}, Relevance: {result.avg_relevance:.3f}\n")
        
        # Run benchmarks for agent without memory
        print("\nTesting agent WITHOUT memory...")
        without_memory_results = []
        for i in range(self.num_conversations):
            print(f"  Conversation {i+1}/{self.num_conversations}:")
            agent = MockAgentWithLangGraph(use_memory=False)
            result = self.run_conversation(agent, i)
            without_memory_results.append(result)
            agent.clear_memory()
            print(f"  Completed. Tokens: {result.total_tokens}, Relevance: {result.avg_relevance:.3f}\n")
        
        self.results = with_memory_results + without_memory_results
        stats = self._calculate_aggregate_stats(with_memory_results, without_memory_results)
        
        print("\nBenchmark completed!")
        return stats
    
    def _calculate_aggregate_stats(self, with_memory: List[BenchmarkResult], 
                                   without_memory: List[BenchmarkResult]) -> Dict[str, Any]:
        """Calculate aggregate statistics from benchmark results"""
        def avg(lst):
            return sum(lst) / len(lst) if lst else 0
        
        with_memory_stats = {
            "avg_relevance": avg([r.avg_relevance for r in with_memory]),
            "avg_tokens": avg([r.total_tokens for r in with_memory]),
            "avg_context_utilization": avg([r.context_utilization for r in with_memory]),
            "avg_memory_hit_rate": avg([r.memory_hit_rate for r in with_memory]),
            "total_conversations": len(with_memory)
        }
        
        without_memory_stats = {
            "avg_relevance": avg([r.avg_relevance for r in without_memory]),
            "avg_tokens": avg([r.total_tokens for r in without_memory]),
            "avg_context_utilization": 0.0,
            "avg_memory_hit_rate": 0.0,
            "total_conversations": len(without_memory)
        }
        
        improvement = {
            "relevance_improvement": ((with_memory_stats["avg_relevance"] - 
                                     without_memory_stats["avg_relevance"]) / 
                                     without_memory_stats["avg_relevance"] * 100) 
                                    if without_memory_stats["avg_relevance"] > 0 else 0,
            "token_efficiency": ((without_memory_stats["avg_tokens"] - 
                                with_memory_stats["avg_tokens"]) / 
                               without_memory_stats["avg_tokens"] * 100)
                              if without_memory_stats["avg_tokens"] > 0 else 0
        }
        
        return {
            "with_memory": with_memory_stats,
            "without_memory": without_memory_stats,
            "improvement": improvement,
            "timestamp": datetime.now().isoformat()
        }
    
    def save_results(self, filepath: str = "benchmark_results.json") -> None:
        """Save benchmark results to JSON file"""
        with_memory_results = [r for r in self.results if r.agent_type == "with_memory"]
        without_memory_results = [r for r in self.results if r.agent_type == "without_memory"]
        
        def avg(lst):
            return sum(lst) / len(lst) if lst else 0
        
        with_memory_stats = {
            "avg_relevance": avg([r.avg_relevance for r in with_memory_results]),
            "avg_tokens": avg([r.total_tokens for r in with_memory_results]),
            "avg_context_utilization": avg([r.context_utilization for r in with_memory_results]),
            "avg_memory_hit_rate": avg([r.memory_hit_rate for r in with_memory_results]),
            "total_conversations": len(with_memory_results)
        }
        
        without_memory_stats = {
            "avg_relevance": avg([r.avg_relevance for r in without_memory_results]),
            "avg_tokens": avg([r.total_tokens for r in without_memory_results]),
            "avg_context_utilization": 0.0,
            "avg_memory_hit_rate": 0.0,
            "total_conversations": len(without_memory_results)
        }
        
        improvement = {
            "relevance_improvement": ((with_memory_stats["avg_relevance"] - 
                                     without_memory_stats["avg_relevance"]) / 
                                     without_memory_stats["avg_relevance"] * 100) 
                                    if without_memory_stats["avg_relevance"] > 0 else 0,
            "token_efficiency": ((without_memory_stats["avg_tokens"] - 
                                with_memory_stats["avg_tokens"]) / 
                               without_memory_stats["avg_tokens"] * 100)
                              if without_memory_stats["avg_tokens"] > 0 else 0
        }
        
        stats = {
            "with_memory": with_memory_stats,
            "without_memory": without_memory_stats,
            "improvement": improvement,
            "timestamp": datetime.now().isoformat()
        }
        
        serializable_results = []
        for result in self.results:
            serializable_result = {
                "agent_type": result.agent_type,
                "conversation_id": result.conversation_id,
                "total_tokens": result.total_tokens,
                "avg_relevance": result.avg_relevance,
                "context_utilization": result.context_utilization,
                "memory_hit_rate": result.memory_hit_rate,
                "turns": [
                    {
                        "user_query": turn.user_query,
                        "agent_response": turn.agent_response,
                        "memory_used": turn.memory_used,
                        "memory_backend": turn.memory_backend,
                        "tokens_used": turn.tokens_used,
                        "relevance_score": turn.relevance_score
                    }
                    for turn in result.turns
                ]
            }
            serializable_results.append(serializable_result)
        
        output = {
            "statistics": stats,
            "detailed_results": serializable_results
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {filepath}")


def run_benchmark(num_conversations: int = 5, turns_per_conversation: int = 3) -> Dict[str, Any]:
    """Convenience function to run benchmark with real LLM"""
    benchmark = BenchmarkSystemReal(num_conversations, turns_per_conversation)
    stats = benchmark.run_benchmark()
    benchmark.save_results()
    return stats
