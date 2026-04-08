"""
build_rag.py
ETL Pipeline: Load PDF -> Clean -> Split -> Embed -> Store in ChromaDB

Usage:
    python build_rag.py                           # Default chunk_size=2000
    python build_rag.py --chunk_size 1000         # Custom chunk_size
    python build_rag.py --chunk_size 3000         # Larger chunks
    python build_rag.py --force                   # Force rebuild even if DB exists
"""

import os
import re
import argparse
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from termcolor import colored
from config import get_embeddings, DATA_FOLDER, DB_FOLDER, FILES


def clean_text(text: str) -> str:
    """
    More robust text cleaning:
    1. Remove multiple newlines
    2. Remove extra spaces
    3. Normalize whitespace
    """
    text = text.replace("\n", " ")
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def build_vector_dbs(chunk_size: int = 2000, chunk_overlap: int = 200, force: bool = False):
    """
    ETL Pipeline: Load PDF -> Clean -> Split -> Embed -> Store in ChromaDB
    
    Args:
        chunk_size: Size of text chunks (default 2000 as per assignment)
        chunk_overlap: Overlap between chunks
        force: If True, rebuild even if DB already exists
    """
    embeddings = get_embeddings()

    if not os.path.exists(DATA_FOLDER):
        os.makedirs(DATA_FOLDER)
        print(colored(f"⚠️ Warning: {DATA_FOLDER} directory was empty. Creating it...", "yellow"))

    # Dynamic file discovery
    all_files = FILES.copy()
    if os.path.exists(DATA_FOLDER):
        for f in os.listdir(DATA_FOLDER):
            if f.endswith(".pdf"):
                key = f.split(".")[0].lower()
                if key not in all_files:
                    all_files[key] = f
                    print(colored(f"✨ Found new document: {f} (Setting key to '{key}')", "green"))

    for key, filename in all_files.items():
        persist_dir = os.path.join(DB_FOLDER, key)
        file_path = os.path.join(DATA_FOLDER, filename)

        if os.path.exists(persist_dir) and not force:
            print(colored(f"✅ DB for '{key}' already exists at {persist_dir}. Skipping...", "yellow"))
            print(colored(f"   (Use --force to rebuild)", "yellow"))
            continue

        if not os.path.exists(file_path):
            print(colored(f"❌ Missing source file: {filename}", "red"))
            print(colored(f"   Expected at: {file_path}", "red"))
            continue

        print(colored(f"🔨 Building Vector Index for '{key}' (chunk_size={chunk_size})...", "cyan"))

        # 1. Load PDF
        loader = PyMuPDFLoader(file_path)
        docs = loader.load()
        print(f"   - Loaded {len(docs)} pages.")

        # 2. Clean & Split
        for doc in docs:
            doc.page_content = clean_text(doc.page_content)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        splits = splitter.split_documents(docs)
        print(f"   - Split into {len(splits)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap}).")

        # 3. Embed & Store
        print("   - Embedding and storing... (This may take a while)")
        Chroma.from_documents(splits, embeddings, persist_directory=persist_dir)
        print(colored(f"🎉 Successfully built DB for '{key}'!", "green"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build RAG Vector Databases from PDFs")
    parser.add_argument("--chunk_size", type=int, default=2000,
                        help="Chunk size for text splitting (default: 2000)")
    parser.add_argument("--chunk_overlap", type=int, default=200,
                        help="Chunk overlap for text splitting (default: 200)")
    parser.add_argument("--force", action="store_true",
                        help="Force rebuild even if DB exists")
    args = parser.parse_args()

    build_vector_dbs(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        force=args.force
    )
