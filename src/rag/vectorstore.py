from __future__ import annotations

import os

from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from rag.config import get_settings


def ensure_pinecone_index() -> None:
    settings = get_settings()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    existing = pc.list_indexes().names()
    if settings.pinecone_index_name not in existing:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=settings.pinecone_dimension,
            metric=settings.pinecone_metric,
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )


def get_vectorstore(embeddings) -> PineconeVectorStore:
    settings = get_settings()
    os.environ["PINECONE_API_KEY"] = settings.pinecone_api_key
    ensure_pinecone_index()
    return PineconeVectorStore.from_existing_index(
        index_name=settings.pinecone_index_name,
        embedding=embeddings,
        text_key="text",
    )
