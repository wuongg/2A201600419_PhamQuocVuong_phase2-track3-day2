# Lab 17 - Memory System Implementation

Complete implementation of a multi-backend memory system with intelligent routing, context management, and benchmarking using OpenAI API.

## Features

### 1. Four Memory Backends
- **ConversationBufferMemory**: Short-term memory using in-memory buffer
- **FileBasedMemory**: Long-term persistent memory using file storage (Redis-like)
- **JSON Episodic Log**: File-based episodic memory storage
- **SimpleSemanticMemory**: Semantic memory using keyword matching (Chroma-like)

### 2. Memory Router
Intelligent routing system that selects the appropriate memory backend based on query intent:
- User preference queries → ConversationBufferMemory
- Factual recall queries → FileBasedMemory
- Experience recall queries → JSON episodic log
- Semantic/contextual queries → SimpleSemanticMemory

### 3. Context Window Management
Auto-trim system with 4-level priority eviction:
- **Level 1 (Highest)**: System messages
- **Level 2**: Recent user messages
- **Level 3**: Recent assistant messages
- **Level 4 (Lowest)**: Old messages

Features:
- Automatic trimming when near token limit
- Priority-based eviction
- Time-based decay of message priority
- Importance scoring for selective retention

### 4. Benchmark System
Comprehensive benchmarking comparing agents with and without memory:
- Multi-turn conversations
- Response relevance measurement
- Context utilization tracking
- Token efficiency analysis
- Memory hit rate calculation

### 5. Report Generation
Detailed benchmark reports including:
- Comparison tables (with/without memory)
- Memory hit rate analysis by backend
- Token budget breakdown
- Per-conversation analysis

## Installation

```bash
pip install openai python-dotenv
```

## Configuration

Create a `.env` file with your OpenAI API key:
```
OPENAI_API_KEY=your_api_key_here
```

## Usage

### Run Complete Benchmark
```bash
python main.py
```

This will:
1. Run the benchmark with conversations
2. Generate comprehensive reports in the `reports/` directory
3. Save raw results to `benchmark_results.json`

### Individual Components

#### Test Memory Backends
```python
from memory_backends import create_memory_backend

# Create different backends
buffer = create_memory_backend("buffer")
file_based = create_memory_backend("redis")
json_log = create_memory_backend("json")
semantic = create_memory_backend("chroma")

# Add messages
buffer.add_message("user", "Hello!")
buffer.add_message("assistant", "Hi there!")

# Retrieve messages
messages = buffer.get_messages(limit=5)
```

#### Test Memory Router
```python
from memory_router import create_default_router

router = create_default_router()

# Route a query
intent, messages = router.route_query("I prefer short answers")
print(f"Detected intent: {intent}")

# Add message to all backends
router.add_message_to_all("user", "My preference is...")
```

#### Test Context Manager
```python
from context_manager import create_context_manager

ctx = create_context_manager(max_tokens=4096)

# Add messages with priority
ctx.add_message("system", "You are a helpful assistant")
ctx.add_message("user", "Tell me about AI")

# Get context statistics
stats = ctx.get_stats()
print(f"Token utilization: {stats['utilization']:.2%}")

# Get token budget breakdown
budget = ctx.get_token_budget_breakdown()
```

#### Use Real Agent with OpenAI
```python
from agent import MockAgentWithRealLLM

agent = MockAgentWithRealLLM(use_memory=True)
response, metadata = agent.generate_response("What is AI?")
print(f"Response: {response}")
print(f"Tokens used: {metadata['tokens_used']}")
```

## Project Structure

```
lab17/
├── main.py                      # Entry point
├── agent.py                     # OpenAI agent implementation
├── memory_backends.py           # 4 memory backend implementations
├── memory_router.py             # Intent-based memory router
├── context_manager.py           # Context window management
├── benchmark.py                 # Benchmark system
├── report_generator.py          # Report generation
├── requirements.txt            # Python dependencies
├── .env                        # OpenAI API key
├── README.md                    # This file
├── benchmark_results.json       # Generated benchmark data
├── episodic_memory.json         # JSON episodic log
├── file_memory.pkl              # File-based memory storage
├── semantic_memory.json         # Semantic memory storage
└── reports/                     # Generated reports
    └── benchmark_report.txt
```

## Benchmark Metrics

### Response Relevance
Measures how well the agent's response matches the user's query (0.0 to 1.0)

### Context Utilization
Proportion of turns where context was successfully retrieved from memory

### Memory Hit Rate
Proportion of turns where memory retrieval improved response quality

### Token Efficiency
Percentage of tokens saved by using memory vs. without memory

## Notes

- Uses OpenAI API for real LLM responses
- File-based storage instead of Redis (no Redis server required)
- Simple keyword matching instead of ChromaDB (no vector database required)
- All memory backends use Python standard library + file storage
