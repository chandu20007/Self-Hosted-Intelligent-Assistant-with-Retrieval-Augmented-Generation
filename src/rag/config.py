from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    pinecone_api_key: str
    pinecone_index_name: str
    pinecone_cloud: str
    pinecone_region: str
    pinecone_dimension: int
    pinecone_metric: str
    ollama_base_url: str
    ollama_model: str
    ollama_embed_model: str
    rag_top_k: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    pinecone_api_key = os.getenv("PINECONE_API_KEY", "").strip()
    pinecone_index_name = os.getenv("PINECONE_INDEX_NAME", "").strip()
    pinecone_cloud = os.getenv("PINECONE_CLOUD", "aws").strip()
    pinecone_region = os.getenv("PINECONE_REGION", "us-east-1").strip()
    pinecone_dimension = int(os.getenv("PINECONE_DIMENSION", "768"))
    pinecone_metric = os.getenv("PINECONE_METRIC", "cosine").strip()
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.1").strip()
    ollama_embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip()
    rag_top_k = int(os.getenv("RAG_TOP_K", "4"))

    missing = [
        name
        for name, value in {
            "PINECONE_API_KEY": pinecone_api_key,
            "PINECONE_INDEX_NAME": pinecone_index_name,
        }.items()
        if not value
    ]

    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

    return Settings(
        pinecone_api_key=pinecone_api_key,
        pinecone_index_name=pinecone_index_name,
        pinecone_cloud=pinecone_cloud,
        pinecone_region=pinecone_region,
        pinecone_dimension=pinecone_dimension,
        pinecone_metric=pinecone_metric,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        ollama_embed_model=ollama_embed_model,
        rag_top_k=rag_top_k,
    )
