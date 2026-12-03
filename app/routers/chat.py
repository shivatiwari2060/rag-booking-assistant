import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import Booking, get_db
from app.embeddings import Embedder, get_embedder
from app.llm import GroqClient, get_llm
from app.schemas import (
    BookingOut,
    ChatRequest,
    ChatResponse,
    HistoryMessage,
    HistoryResponse,
)
from app.services.chat_service import handle_message
from app.services.memory import ChatMemory, get_memory
from app.vector_store import VectorStore, get_vector_store

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    llm: Annotated[GroqClient, Depends(get_llm)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    store: Annotated[VectorStore, Depends(get_vector_store)],
    memory: Annotated[ChatMemory, Depends(get_memory)],
    db: Annotated[Session, Depends(get_db)],
) -> ChatResponse:
    """Send a message. Omit session_id on the first message and reuse the returned one."""
    if request.session_id is None:
        session_id = uuid.uuid4().hex
    elif memory.session_exists(request.session_id):
        session_id = request.session_id
    else:
        raise HTTPException(
            404, "Session not found or expired. Omit session_id to start a new one."
        )

    return handle_message(session_id, request.message, llm, embedder, store, memory, db)


@router.get("/chat/{session_id}/history", response_model=HistoryResponse)
def get_history(
    session_id: str, memory: Annotated[ChatMemory, Depends(get_memory)]
) -> HistoryResponse:
    if not memory.session_exists(session_id):
        raise HTTPException(404, "Session not found or expired")
    messages = [HistoryMessage(**m) for m in memory.get_history(session_id)]
    return HistoryResponse(session_id=session_id, messages=messages)


@router.get("/bookings", response_model=list[BookingOut], tags=["bookings"])
def list_bookings(db: Annotated[Session, Depends(get_db)]) -> list[Booking]:
    return list(db.scalars(select(Booking).order_by(Booking.id.desc())))
