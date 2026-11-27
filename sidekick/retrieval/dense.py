"""Dense vectors in Qdrant: server mode in Docker, embedded local mode for development."""

from __future__ import annotations

import uuid
from typing import Any

from sidekick.retrieval.chunking import Chunk

_NAMESPACE = uuid.UUID("6f1c2b0e-6f0a-4b8e-9d3c-5a1e2f3b4c5d")


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be ints or UUIDs; derive a stable UUID from the chunk id."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class QdrantStore:
    def __init__(self, collection: str, url: str = "", path: str = ".qdrant") -> None:
        from qdrant_client import QdrantClient

        self.client = QdrantClient(url=url) if url else QdrantClient(path=path)
        self.collection = collection

    def exists(self) -> bool:
        return bool(self.client.collection_exists(self.collection))

    def recreate(self, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        if self.exists():
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(id=point_id(c.chunk_id), vector=v, payload=c.to_dict())
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points)

    def search(self, vector: list[float], limit: int) -> list[tuple[str, float]]:
        result: Any = self.client.query_points(
            self.collection, query=vector, limit=limit, with_payload=True
        )
        return [(p.payload["chunk_id"], float(p.score)) for p in result.points]
