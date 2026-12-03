import uuid
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import get_settings


@dataclass
class RetrievedChunk:
    text: str
    score: float
    document_id: int
    filename: str
    chunk_index: int


class VectorStore:
    """Small wrapper around Qdrant with only the calls this app needs."""

    def __init__(self, url: str, collection: str) -> None:
        self.client: QdrantClient = QdrantClient(url=url)
        self.collection: str = collection

    def ensure_collection(self, vector_size: int) -> None:
        """Create the collection if missing. vector_size comes from the embedding model."""
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def add_chunks(
        self, document_id: int, filename: str, chunks: list[str], vectors: list[list[float]]
    ) -> None:
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": i,
                    "text": chunk,
                },
            )
            for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, vector: list[float], top_k: int) -> list[RetrievedChunk]:
        result = self.client.query_points(
            collection_name=self.collection, query=vector, limit=top_k, with_payload=True
        )
        chunks = []
        for point in result.points:
            payload = point.payload or {}
            chunks.append(
                RetrievedChunk(
                    text=payload.get("text", ""),
                    score=point.score,
                    document_id=payload.get("document_id", -1),
                    filename=payload.get("filename", ""),
                    chunk_index=payload.get("chunk_index", -1),
                )
            )
        return chunks


@lru_cache
def get_vector_store() -> VectorStore:
    settings = get_settings()
    return VectorStore(settings.qdrant_url, settings.qdrant_collection)
