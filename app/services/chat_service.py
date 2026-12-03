from sqlalchemy.orm import Session

from app.config import get_settings
from app.embeddings import Embedder
from app.llm import GroqClient
from app.schemas import BookingOut, ChatResponse, SourceChunk
from app.services import booking_service, rag_service
from app.services.memory import ChatMemory
from app.vector_store import VectorStore


def handle_message(
    session_id: str,
    message: str,
    llm: GroqClient,
    embedder: Embedder,
    store: VectorStore,
    memory: ChatMemory,
    db: Session,
) -> ChatResponse:
    """Route one chat message to the booking flow or to RAG, and save it to memory.

    Booking is checked first, but only if a booking is already in progress or the
    message mentions booking. Everything else goes straight to RAG.
    """
    history = memory.get_history(session_id)
    state = memory.get_booking_state(session_id)

    if state is not None or booking_service.looks_like_booking(message):
        turn, new_state = booking_service.process_booking_message(
            llm, db, session_id, message, history, state
        )
        if new_state is None:
            memory.clear_booking_state(session_id)
        else:
            memory.save_booking_state(session_id, new_state)
        state = new_state

        if turn is not None:
            _remember(memory, session_id, message, turn.reply)
            booking = BookingOut.model_validate(turn.booking) if turn.booking else None
            return ChatResponse(
                session_id=session_id, answer=turn.reply, mode="booking", booking=booking
            )

    answer, chunks, standalone = rag_service.answer_question(
        llm, embedder, store, message, history, get_settings().top_k
    )
    if state is not None:

        missing = booking_service.missing_fields(state)
        answer += f"\n\n(Booking still open: {booking_service.ask_for_missing(missing)} "
        answer += "Say 'cancel' to stop.)"

    sources = [
        SourceChunk(
            document_id=c.document_id,
            filename=c.filename,
            chunk_index=c.chunk_index,
            score=round(c.score, 4),
            text=c.text,
        )
        for c in chunks
    ]
    _remember(memory, session_id, message, answer)
    return ChatResponse(
        session_id=session_id, answer=answer, standalone_question=standalone, sources=sources
    )


def _remember(memory: ChatMemory, session_id: str, user_msg: str, reply: str) -> None:
    memory.add_message(session_id, "user", user_msg)
    memory.add_message(session_id, "assistant", reply)
