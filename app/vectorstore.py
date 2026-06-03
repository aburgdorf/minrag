"""Qdrant-backed vector store for document chunks."""

import uuid

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models

from app.config import get_settings

_client: AsyncQdrantClient | None = None


def _get_client() -> AsyncQdrantClient:
    global _client
    if _client is None:
        settings = get_settings()
        _client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    return _client


async def ensure_collection(vector_size: int) -> None:
    """Create the collection on first use if it does not already exist."""
    client = _get_client()
    settings = get_settings()
    if not await client.collection_exists(settings.qdrant_collection):
        await client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(
                size=vector_size, distance=models.Distance.COSINE
            ),
        )


async def upsert(texts: list[str], vectors: list[list[float]]) -> list[str]:
    """Store texts with their vectors, returning the generated point ids."""
    client = _get_client()
    settings = get_settings()
    ids = [str(uuid.uuid4()) for _ in texts]
    points = [
        models.PointStruct(id=pid, vector=vec, payload={"text": text})
        for pid, vec, text in zip(ids, vectors, texts)
    ]
    await client.upsert(collection_name=settings.qdrant_collection, points=points)
    return ids


async def search(vector: list[float], top_k: int) -> list[dict]:
    """Return the most similar stored chunks for a query vector."""
    client = _get_client()
    settings = get_settings()
    hits = await client.search(
        collection_name=settings.qdrant_collection,
        query_vector=vector,
        limit=top_k,
    )
    return [{"text": h.payload["text"], "score": h.score} for h in hits]
