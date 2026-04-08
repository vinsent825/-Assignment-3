"""
chunk_size_experiment.py
Chunk Size Impact Analysis for Assignment 3 Report

Analyzes how different chunk_size values affect the ability to answer 
questions about large tables (like the Balance Sheet).

Trade-off: "Context Precision" (small chunks) vs "Context Completeness" (large chunks)

Usage:
    python chunk_size_experiment.py
"""

import os
import time
import json
from typing import Dict, List
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from termcolor import colored

from config import get_llm, DATA_FOLDER, FILES, LOCAL_EMBEDDING_MODEL
from build_rag import clean_text


# ==============================================================================
# Chunk Sizes to Test
# ==============================================================================
CHUNK_SIZES = [500, 1000, 2000, 3000, 4000]

# ==============================================================================
# Test Queries - Mix of simple lookups and complex table queries
# ==============================================================================
TEST_QUERIES = [
    {
        "name": "Simple Lookup: Apple Revenue",
        "query": "What was Apple's Total Net Sales in 2024?",
        "expected": ["391,035", "391"],
        "company": "apple",
        "type": "simple"
    },
    {
        "name": "Table Query: Apple Balance Sheet - Total Assets",
        "query": "What were Apple's Total Assets as reported on the Balance Sheet for 2024?",
        "expected": ["364,980", "364"],
        "company": "apple",
        "type": "table"
    },
    {
        "name": "Table Query: Tesla Balance Sheet - Total Stockholders Equity",
        "query": "What was Tesla's Total Stockholders' Equity in 2024?",
        "expected": ["72,941", "72"],
        "company": "tesla",
        "type": "table"
    },
    {
        "name": "Multi-line: Apple Cost Breakdown",
        "query": "What was Apple's Cost of sales for Products vs Services in 2024?",
        "expected": ["148,504", "25,119"],
        "company": "apple",
        "type": "table"
    },
    {
        "name": "Detail: Tesla Automotive Revenue vs Energy Revenue",
        "query": "What were Tesla's Automotive sales revenue and Energy generation and storage revenue in 2024?",
        "expected": ["78,512", "10,382"],
        "company": "tesla",
        "type": "table"
    },
]


def build_and_test(chunk_size: int) -> Dict:
    """Build DB with specific chunk_size and test retrieval quality."""
    db_base = f"chroma_db_chunk_{chunk_size}"
    embeddings = HuggingFaceEmbeddings(model_name=LOCAL_EMBEDDING_MODEL)
    retrievers = {}
    total_chunks = 0

    for key, filename in FILES.items():
        persist_dir = os.path.join(db_base, key)
        file_path = os.path.join(DATA_FOLDER, filename)

        if os.path.exists(persist_dir):
            vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
            retrievers[key] = vectorstore.as_retriever(search_kwargs={"k": 3})
            # Count existing chunks
            total_chunks += vectorstore._collection.count()
            continue

        if not os.path.exists(file_path):
            continue

        loader = PyMuPDFLoader(file_path)
        docs = loader.load()
        for doc in docs:
            doc.page_content = clean_text(doc.page_content)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=min(200, chunk_size // 5),
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        splits = splitter.split_documents(docs)
        total_chunks += len(splits)

        vectorstore = Chroma.from_documents(splits, embeddings, persist_directory=persist_dir)
        retrievers[key] = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Evaluate each query
    query_results = []
    for q in TEST_QUERIES:
        company = q["company"]
        if company not in retrievers:
            query_results.append({"name": q["name"], "score": 0, "type": q["type"]})
            continue

        docs = retrievers[company].invoke(q["query"])
        all_content = " ".join([d.page_content for d in docs])

        # Check keyword hits
        hits = sum(1 for kw in q["expected"] if kw in all_content)
        score = hits / len(q["expected"])

        # Check average retrieved chunk length
        avg_chunk_len = sum(len(d.page_content) for d in docs) / max(len(docs), 1)

        query_results.append({
            "name": q["name"],
            "score": score,
            "type": q["type"],
            "avg_chunk_len": avg_chunk_len,
            "found_keywords": hits,
            "total_keywords": len(q["expected"])
        })

    # Aggregate
    all_scores = [r["score"] for r in query_results]
    simple_scores = [r["score"] for r in query_results if r["type"] == "simple"]
    table_scores = [r["score"] for r in query_results if r["type"] == "table"]

    return {
        "chunk_size": chunk_size,
        "total_chunks": total_chunks,
        "overall_score": sum(all_scores) / max(len(all_scores), 1),
        "simple_score": sum(simple_scores) / max(len(simple_scores), 1),
        "table_score": sum(table_scores) / max(len(table_scores), 1),
        "query_results": query_results
    }


def run_experiment():
    """Run the full chunk size experiment."""
    print(colored("=" * 70, "cyan"))
    print(colored("  CHUNK SIZE IMPACT EXPERIMENT", "cyan"))
    print(colored("=" * 70, "cyan"))

    all_results = []

    for cs in CHUNK_SIZES:
        print(colored(f"\n--- Testing chunk_size = {cs} ---", "yellow"))
        start = time.time()
        result = build_and_test(cs)
        elapsed = time.time() - start
        result["build_time_s"] = round(elapsed, 2)
        all_results.append(result)

        print(f"   Total chunks: {result['total_chunks']}")
        print(f"   Overall Score: {result['overall_score']:.2%}")
        print(f"   Simple Queries: {result['simple_score']:.2%}")
        print(f"   Table Queries:  {result['table_score']:.2%}")
        print(f"   Build Time: {elapsed:.2f}s")

        for qr in result["query_results"]:
            status = "✅" if qr["score"] > 0 else "❌"
            print(f"   {status} {qr['name']}: {qr['score']:.2%}")

    # ==============================================================================
    # Summary Table
    # ==============================================================================
    print(colored(f"\n{'='*70}", "magenta"))
    print(colored("  CHUNK SIZE COMPARISON SUMMARY", "magenta"))
    print(colored(f"{'='*70}", "magenta"))

    print(f"\n{'ChunkSize':>10} {'Chunks':>8} {'Overall':>9} {'Simple':>9} {'Table':>9} {'Time(s)':>8}")
    print("-" * 60)
    for r in all_results:
        print(f"{r['chunk_size']:>10} {r['total_chunks']:>8} "
              f"{r['overall_score']:>8.2%} {r['simple_score']:>8.2%} "
              f"{r['table_score']:>8.2%} {r['build_time_s']:>7.2f}")

    # Save results
    output_file = "chunk_size_experiment_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(colored(f"\n📁 Results saved to {output_file}", "green"))

    # Report analysis
    print(colored(f"\n{'='*70}", "cyan"))
    print(colored("  REPORT ANALYSIS: Context Precision vs Context Completeness", "cyan"))
    print(colored(f"{'='*70}", "cyan"))
    print("""
TRADE-OFF ANALYSIS:

1. Small Chunks (500-1000):
   ✅ Context Precision: Each chunk is focused on a single concept/paragraph.
      The retriever returns highly specific, relevant passages.
   ❌ Context Completeness: Large financial tables (Balance Sheet, Income Statement)
      get split across multiple chunks. A single retrieval may miss related rows,
      making it impossible to answer multi-line table queries.
   → Best for: Simple fact lookups ("What is Apple's revenue?")

2. Medium Chunks (2000 - Assignment Default):
   ✅ Good balance: Tables are more likely to remain intact within a single chunk.
   ✅ Retriever can capture both the header row and data rows together.
   ⚠️ Some noise from adjacent unrelated content.
   → Best for: General-purpose financial QA

3. Large Chunks (3000-4000):
   ✅ Context Completeness: Entire financial tables fit in one chunk.
      Multi-line comparisons (Products vs Services cost) are preserved.
   ❌ Context Precision: Chunks contain mixed topics, leading to lower
      semantic similarity scores and potential retrieval of irrelevant sections.
   ❌ May exceed LLM context window limits or cause the LLM to miss key details 
      buried in long passages.
   → Best for: Complex table queries requiring multiple related data points

RECOMMENDATION:
chunk_size=2000 (the assignment default) provides the best balance for 
financial document analysis where tables are moderately sized and queries 
range from simple lookups to multi-field comparisons.
""")


if __name__ == "__main__":
    run_experiment()
