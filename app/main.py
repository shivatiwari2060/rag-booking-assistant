import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.database import init_db
from app.embeddings import get_embedder
from app.llm import LLMError, LLMRateLimitError
from app.routers import chat, ingest
from app.vector_store import get_vector_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:

    init_db()
    embedder = get_embedder()
    get_vector_store().ensure_collection(embedder.vector_size)
    yield


app = FastAPI(title="RAG Booking Assistant", lifespan=lifespan)
app.include_router(ingest.router)
app.include_router(chat.router)


@app.exception_handler(LLMRateLimitError)
def rate_limit_handler(request: Request, exc: LLMRateLimitError) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"detail": "Groq free-tier rate limit hit. Please wait a few seconds and retry."},
        headers={"Retry-After": "10"},
    )


@app.exception_handler(LLMError)
def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    logger.error("LLM error: %s", exc)
    return JSONResponse(status_code=502, content={"detail": f"LLM service error: {exc}"})


@app.exception_handler(redis.ConnectionError)
def redis_down_handler(request: Request, exc: redis.ConnectionError) -> JSONResponse:
    return JSONResponse(
        status_code=503, content={"detail": "Redis is not reachable. Is docker compose running?"}
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
