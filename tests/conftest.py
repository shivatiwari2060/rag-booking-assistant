from collections.abc import Iterator
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import fakeredis
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.embeddings import get_embedder
from app.llm import GroqClient, get_llm
from app.main import app
from app.services.memory import ChatMemory, get_memory
from app.vector_store import RetrievedChunk, get_vector_store


def groq_reply(content: str) -> SimpleNamespace:
    """Build an object shaped like the Groq SDK's chat completion response."""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def make_fake_llm(replies: list[str]) -> GroqClient:
    """A real GroqClient whose SDK client is mocked, so no network calls happen."""
    llm = GroqClient(api_key="", model="test-model", timeout=5, max_retries=2)
    llm.client = MagicMock()
    llm.client.chat.completions.create.side_effect = [groq_reply(r) for r in replies]
    return llm


def mocked_create(llm: GroqClient) -> MagicMock:
    """The mocked `chat.completions.create`, for setting side effects or counting calls."""
    return cast(MagicMock, llm.client).chat.completions.create


class FakeEmbedder:
    vector_size = 3

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_one(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class FakeVectorStore:
    """Keeps chunks in a list and returns the first few for any search."""

    def __init__(self) -> None:
        self.chunks: list[RetrievedChunk] = []

    def add_chunks(
        self, document_id: int, filename: str, chunks: list[str], vectors: list[list[float]]
    ) -> None:
        for i, text in enumerate(chunks):
            self.chunks.append(RetrievedChunk(text, 0.9, document_id, filename, i))

    def search(self, vector: list[float], top_k: int) -> list[RetrievedChunk]:
        return self.chunks[:top_k]


@pytest.fixture
def db_session() -> Iterator[Session]:
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    yield session
    session.close()


@pytest.fixture
def memory() -> ChatMemory:
    return ChatMemory(fakeredis.FakeRedis(decode_responses=True), limit=10, ttl=600)


@pytest.fixture
def client(db_session: Session, memory: ChatMemory) -> Iterator[TestClient]:
    """Test client with every external service swapped for a fake.

    Not using `with TestClient(...)` on purpose, so the startup hook that loads the
    real model and connects to Qdrant doesn't run.
    """
    store = FakeVectorStore()
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_memory] = lambda: memory
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_llm_replies(replies: list[str]) -> GroqClient:
    llm = make_fake_llm(replies)
    app.dependency_overrides[get_llm] = lambda: llm
    return llm
