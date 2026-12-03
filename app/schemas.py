from datetime import date, datetime, time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.chunking import ChunkStrategy


class IngestResponse(BaseModel):
    document_id: int
    filename: str
    chunking_strategy: ChunkStrategy
    num_chunks: int
    num_characters: int


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_type: str
    chunking_strategy: str
    num_chunks: int
    num_characters: int
    uploaded_at: datetime


class ChatRequest(BaseModel):
    session_id: str | None = Field(None, description="Leave empty to start a new conversation")
    message: str = Field(min_length=1, max_length=2000)


class SourceChunk(BaseModel):
    document_id: int
    filename: str
    chunk_index: int
    score: float
    text: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    mode: Literal["rag", "booking"] = "rag"
    standalone_question: str | None = None
    sources: list[SourceChunk] = []
    booking: "BookingOut | None" = None


class HistoryMessage(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]


class BookingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    name: str
    email: str
    interview_date: date
    interview_time: time
    created_at: datetime
