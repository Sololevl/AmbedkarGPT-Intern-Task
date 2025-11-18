#!/usr/bin/env python3
"""
AmbedkarGPT-Intern-Task: simple CLI Q&A over speech.txt using LangChain + Chroma + HuggingFaceEmbeddings + Ollama.

How it works (high level):
1. Load speech.txt
2. Split into chunks (CharacterTextSplitter)
3. Compute embeddings with HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2)
4. Store/reuse vectors in local Chroma persistent directory
5. At query time, retrieve relevant chunks and ask Ollama (Mistral 7B) using LangChain RetrievalQA
"""

import argparse
import os
import sys
from pathlib import Path


# Document loader
try:
    from langchain_community.document_loaders import TextLoader
except Exception:
    try:
        from langchain.document_loaders import TextLoader
    except Exception as e:
        raise ImportError("Could not import TextLoader from langchain_community.document_loaders or langchain.document_loaders") from e

# Text splitter
try:
    # modular package
    from langchain_text_splitters import CharacterTextSplitter
except Exception:
    try:
        from langchain.text_splitters import CharacterTextSplitter
    except Exception as e:
        raise ImportError("Could not import CharacterTextSplitter from langchain_text_splitters or langchain.text_splitters") from e

# Embeddings (use langchain-huggingface package)
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:
    try:
        from langchain.embeddings import HuggingFaceEmbeddings
    except Exception as e:
        raise ImportError("Could not import HuggingFaceEmbeddings from langchain_huggingface or langchain.embeddings") from e

# Vectorstore (Chroma)
try:
    from langchain_community.vectorstores import Chroma
except Exception:
    try:
        from langchain.vectorstores import Chroma
    except Exception as e:
        raise ImportError("Could not import Chroma from langchain_community.vectorstores or langchain.vectorstores") from e

# Ollama LLM + retrieval chain
try:
    from langchain_community.llms import Ollama
except Exception:
    try:
        from langchain.llms import Ollama
    except Exception as e:
        raise ImportError("Could not import Ollama from langchain_community.llms or langchain.llms") from e

# RetrievalQA chain (still from langchain.chains in current versions)
try:
    from langchain.chains import RetrievalQA
except Exception:
    raise ImportError("Could not import RetrievalQA from langchain.chains")

# Configuration
SPEECH_PATH = "speech.txt"
CHROMA_DIR = "chroma_db"  # persistent directory for Chroma
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def build_vectorstore(speech_path: str, persist_directory: str) -> Chroma:
    """
    Load text, split into chunks, compute embeddings and store in Chroma.
    If a Chroma DB already exists at persist_directory, it will be loaded instead of recreated.
    """
    # If DB already exists, load it
    if os.path.isdir(persist_directory) and len(os.listdir(persist_directory)) > 0:
        print(f"[INFO] Loading existing Chroma DB from '{persist_directory}'...")
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        vectordb = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
        return vectordb

    # Load the speech
    if not os.path.exists(speech_path):
        raise FileNotFoundError(f"Speech file not found at {speech_path}")

    print(f"[INFO] Loading text from '{speech_path}'...")
    loader = TextLoader(speech_path, encoding="utf-8")
    docs = loader.load()

    # Split into chunks
    print(f"[INFO] Splitting text into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    splitter = CharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunked_docs = splitter.split_documents(docs)

    # Create embeddings
    print(f"[INFO] Creating embeddings using HuggingFace model: {EMBEDDING_MODEL_NAME} ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # Create Chroma vector store
    print(f"[INFO] Creating Chroma vector store at '{persist_directory}' ...")
    vectordb = Chroma.from_documents(documents=chunked_docs, embedding=embeddings, persist_directory=persist_directory)

    # Persist to disk
    vectordb.persist()
    print("[INFO] Vectorstore created and persisted.")
    return vectordb

def create_qa_chain(vectordb: Chroma) -> RetrievalQA:
    """
    Create a RetrievalQA chain using Ollama LLM and the Chroma retriever.
    """
    print("[INFO] Creating retriever from vectorstore...")
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    print("[INFO] Instantiating Ollama LLM (ensure ollama daemon is running with Mistral-7B)...")
    # Default parameters - adjust temperature, max_tokens as needed
    llm = Ollama(model="mistral", temperature=0.0)

    # Create RetrievalQA chain (uses retrieved context + question -> prompt to LLM)
    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
    return qa_chain

def answer_query(qa_chain: RetrievalQA, query: str):
    """
    Query the RetrievalQA chain and print the answer and sources.
    """
    print(f"\n[QUERY] {query}\n")
    result = qa_chain({"query": query})
    answer = result.get("result") or result.get("answer")  # langchain version differences
    docs = result.get("source_documents") or result.get("source_documents", [])

    print("=== Answer ===")
    print(answer.strip() if isinstance(answer, str) else answer)
    print("\n=== Source Chunks (showing up to 3) ===")
    for i, d in enumerate(docs[:3]):
        print(f"\n--- Source chunk {i+1} ---")
        # We show the chunk content and an optional metadata snippet
        print(d.page_content.strip())
        if hasattr(d, "metadata") and d.metadata:
            print("metadata:", d.metadata)

def main():
    parser = argparse.ArgumentParser(description="AmbedkarGPT-Intern-Task: Q&A over speech.txt")
    parser.add_argument("--build", action="store_true", help="(Re)build embeddings & vector store from speech.txt")
    parser.add_argument("--query", type=str, default=None, help="Ask a question about the speech (required unless --build only).")
    parser.add_argument("--persist_dir", type=str, default=CHROMA_DIR, help="Directory to persist Chroma DB")
    args = parser.parse_args()

    # Build or load vectorstore
    if args.build:
        print("[ACTION] Building (or re-building) the vector store...")
        vectordb = build_vectorstore(SPEECH_PATH, args.persist_dir)
    else:
        # lazy load (if exists), else build
        try:
            vectordb = build_vectorstore(SPEECH_PATH, args.persist_dir)
        except Exception as e:
            print("[ERROR] Failed to build/load vectorstore:", e)
            sys.exit(1)

    # If user provided a query, answer it
    if args.query:
        qa_chain = create_qa_chain(vectordb)
        answer_query(qa_chain, args.query)
    else:
        print("\n[INFO] No query provided. You can ask a question with --query \"Your question here\".")
        print("Example: python main.py --query \"What is the real remedy to caste?\"")

if __name__ == "__main__":
    main()
