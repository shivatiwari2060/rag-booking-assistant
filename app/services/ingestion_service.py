import io
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sqlalchemy.orm import Session

from app.chunking import ChunkStrategy, chunk_text
from app.database import Document
from app.embeddings import Embedder
from app.vector_store import VectorStore

ALLOWED_TYPES = {".pdf", ".txt"}


class IngestionError(Exception):
    """Raised for problems with the uploaded file itself (wrong type, empty, unreadable)."""


def get_file_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise IngestionError(f"Unsupported file type '{suffix or 'none'}'. Upload a .pdf or .txt")
    return suffix.lstrip(".")


def extract_text(data: bytes, file_type: str) -> str:
    """Get plain text out of the uploaded bytes."""
    if file_type == "pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [page.extract_text() or "" for page in reader.pages]
        except PdfReadError as exc:
            raise IngestionError(f"Could not read PDF: {exc}") from exc

        return "\n\n".join(pages)

    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:

        return data.decode("latin-1")


def ingest_document(
    db: Session,
    embedder: Embedder,
    store: VectorStore,
    filename: str,
    data: bytes,
    strategy: ChunkStrategy,
    chunk_size: int,
    overlap: int,
) -> Document:
    """Full pipeline: extract -> chunk -> embed -> store in Qdrant -> save metadata."""
    file_type = get_file_type(filename)
    if not data:
        raise IngestionError("The uploaded file is empty")

    text = extract_text(data, file_type).strip()
    if not text:
        raise IngestionError("No text could be extracted (scanned PDFs are not supported)")

    try:
        chunks = chunk_text(text, strategy, chunk_size, overlap)
    except ValueError as exc:
        raise IngestionError(str(exc)) from exc

    vectors = embedder.embed(chunks)

    document = Document(
        filename=filename,
        file_type=file_type,
        chunking_strategy=strategy.value,
        num_chunks=len(chunks),
        num_characters=len(text),
    )
    db.add(document)
    db.flush()  

    try:
        store.add_chunks(document.id, filename, chunks, vectors)
    except Exception:

        db.rollback()
        raise
    db.commit()
    return document
