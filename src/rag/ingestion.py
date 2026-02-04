from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def discover_files(path: str) -> List[Path]:
    root = Path(path).expanduser().resolve()
    if root.is_file() and root.suffix.lower() in SUPPORTED_EXTENSIONS:
        return [root]

    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")

    return [
        file
        for file in root.rglob("*")
        if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def load_documents(files: Iterable[Path]) -> List[Document]:
    documents: List[Document] = []
    for file in files:
        suffix = file.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(file))
        elif suffix == ".txt":
            loader = TextLoader(str(file), encoding="utf-8")
        elif suffix == ".docx":
            loader = UnstructuredWordDocumentLoader(str(file))
        else:
            continue

        documents.extend(loader.load())
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(documents)
