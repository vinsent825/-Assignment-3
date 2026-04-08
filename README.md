# Assignment 3: Autonomous Multi-Doc Financial Analyst

## Overview
This project implements a **state-aware RAG (Retrieval-Augmented Generation) system** capable of **Self-Correction** and **Intelligent Routing** using LangGraph. It analyzes Apple and Tesla 10-K financial reports to answer complex financial queries.

## Architecture

### LangChain (Legacy) - Task A
A **ReAct (Reasoning + Acting)** agent that follows a structured Thought → Action → Observation loop to search financial documents and produce answers.

### LangGraph - Tasks B~E
A state-aware graph workflow with the following nodes:

```
[User Question]
       ↓
   [RETRIEVE] ← Task B: Intelligent Router (apple/tesla/both/none)
       ↓
 [GRADE DOCS] ← Task C: Relevance Grader (yes/no)
       ↓
   yes → [GENERATE] ← Task E: Final Generator (cite sources, English only)
   no  → [REWRITE]  ← Task D: Query Rewriter (financial terminology)
              ↓
         [RETRIEVE] (loop back, max 2 retries)
```

## File Structure

| File | Description |
|------|-------------|
| `config.py` | Configuration: API keys, embedding model, LLM factory |
| `build_rag.py` | ETL pipeline: PDF → Clean → Split → Embed → ChromaDB |
| `langgraph_agent.py` | **Main workspace**: All 5 tasks implemented here |
| `evaluator.py` | Benchmark testing with LLM-as-a-Judge scoring |
| `embedding_comparison.py` | Experiment: Compare 2+ embedding models |
| `chunk_size_experiment.py` | Experiment: Analyze chunk_size trade-offs |
| `.env_example` | Template for environment variables |
| `requirements.txt` | Python dependencies |

## Setup

### 1. Environment
```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
# venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

### 2. API Key
```bash
cp .env_example .env
# Edit .env and add your GOOGLE_API_KEY
```

### 3. Data
Place the following PDFs in the `data/` folder:
- `FY24_Q4_Consolidated_Financial_Statements.pdf` (Apple)
- `tsla-20241231-gen.pdf` (Tesla)

### 4. Build Vector Database
```bash
python build_rag.py
```

### 5. Run Evaluation
```bash
python evaluator.py
```

## Experiments for Report

### Embedding Model Comparison (20 pts)
```bash
python embedding_comparison.py
```
Compares:
- **Model A**: `paraphrase-multilingual-MiniLM-L12-v2` (multilingual)
- **Model B**: `all-MiniLM-L6-v2` (English-only)

### Chunk Size Analysis (20 pts)
```bash
python chunk_size_experiment.py
```
Tests chunk_size = [500, 1000, 2000, 3000, 4000] and analyzes the trade-off between Context Precision and Context Completeness.

### LangGraph vs LangChain Comparison (30 pts)
Run evaluator.py in both modes:
```bash
# In evaluator.py, set TEST_MODE = "GRAPH"
python evaluator.py

# In evaluator.py, set TEST_MODE = "LEGACY"
python evaluator.py
```
Compare scores, error handling, and architectural differences.

## Key Design Decisions

1. **Router Prompt**: Uses structured JSON output for reliable parsing
2. **Grader**: Binary yes/no with strict relevance criteria
3. **Rewriter**: Maps vague terms to SEC 10-K financial terminology
4. **Generator**: Enforces English-only output, year precision, and source citations
5. **ReAct Prompt**: Includes behavioral constraints (honesty, year awareness, English)

## Author
- vinsent825
- Course: Assignment 3 - Autonomous Multi-Doc Financial Analyst
