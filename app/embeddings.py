from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import get_settings


class Embedder:
    """Wraps a local sentence-transformers model (runs on CPU, no API key needed)."""

    def __init__(self, model_name: str) -> None:
        self.model: SentenceTransformer = SentenceTransformer(model_name)
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError(f"Could not read vector size from model {model_name}")
        self.vector_size: int = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


@lru_cache
def get_embedder() -> Embedder:
    """Load the model only once. Called at startup so the first request isn't slow."""
    return Embedder(get_settings().embedding_model)
