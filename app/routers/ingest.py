from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.chunking import ChunkStrategy
from app.config import get_settings
from app.database import Document, get_db
from app.embeddings import Embedder, get_embedder
from app.schemas import DocumentOut, IngestResponse
from app.services.ingestion_service import IngestionError, ingest_document
from app.vector_store import VectorStore, get_vector_store

router = APIRouter(tags=["ingestion"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    file: Annotated[UploadFile, File(description=".pdf or .txt file")],
    db: Annotated[Session, Depends(get_db)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    store: Annotated[VectorStore, Depends(get_vector_store)],
    strategy: Annotated[ChunkStrategy, Form()] = ChunkStrategy.FIXED,
    chunk_size: Annotated[int, Form(gt=0, le=5000)] = 500,
    overlap: Annotated[int, Form(ge=0)] = 50,
) -> IngestResponse:
    """Upload a document, chunk it with the chosen strategy and index it."""
    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"File is larger than {get_settings().max_upload_mb} MB")

    try:
        doc = ingest_document(
            db, embedder, store, file.filename or "", data, strategy, chunk_size, overlap
        )
    except IngestionError as exc:
        raise HTTPException(400, str(exc)) from exc

    return IngestResponse(
        document_id=doc.id,
        filename=doc.filename,
        chunking_strategy=strategy,
        num_chunks=doc.num_chunks,
        num_characters=doc.num_characters,
    )


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(db: Annotated[Session, Depends(get_db)]) -> list[Document]:
    return list(db.scalars(select(Document).order_by(Document.id.desc())))
