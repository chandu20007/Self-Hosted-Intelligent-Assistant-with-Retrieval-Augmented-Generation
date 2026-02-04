from __future__ import annotations

import argparse

from rag.embeddings import get_embeddings
from rag.ingestion import discover_files, load_documents, split_documents
from rag.vectorstore import get_vectorstore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest documents into Pinecone.")
    parser.add_argument("path", help="File or folder containing PDF/TXT/DOCX documents")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = discover_files(args.path)
    if not files:
        raise ValueError("No supported documents found.")

    documents = load_documents(files)
    chunks = split_documents(documents)

    embeddings = get_embeddings()
    vectorstore = get_vectorstore(embeddings)
    vectorstore.add_documents(chunks)

    print(f"Ingested {len(chunks)} chunks from {len(files)} files.")


if __name__ == "__main__":
    main()
