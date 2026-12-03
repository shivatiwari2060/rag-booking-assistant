import re
from enum import Enum


class ChunkStrategy(str, Enum):
    FIXED = "fixed"
    PARAGRAPH = "paragraph"


def fixed_size_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Cut text into pieces of chunk_size characters.

    Each chunk repeats the last `overlap` characters of the previous one, so a sentence
    that gets cut at a boundary still appears whole in at least one chunk most of the time.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def _split_sentences(paragraph: str) -> list[str]:

    parts = re.split(r"(?<=[.!?])\s+", paragraph)
    return [p.strip() for p in parts if p.strip()]


def paragraph_chunks(text: str, max_chunk_size: int = 800) -> list[str]:
    """Chunk along natural boundaries.

    Paragraphs (split on blank lines) are packed together until adding the next one
    would go over max_chunk_size. A paragraph that is too big on its own is split into
    sentences, and those are packed the same way. A single sentence that is still too
    long falls back to fixed-size cutting.
    """
    if max_chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


    pieces: list[str] = []
    for para in paragraphs:
        para = " ".join(para.split())
        if len(para) <= max_chunk_size:
            pieces.append(para)
            continue
        for sentence in _split_sentences(para):
            if len(sentence) <= max_chunk_size:
                pieces.append(sentence)
            else:
                pieces.extend(fixed_size_chunks(sentence, max_chunk_size, 0))


    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= max_chunk_size:
            current = candidate
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def chunk_text(
    text: str, strategy: ChunkStrategy, chunk_size: int = 500, overlap: int = 50
) -> list[str]:
    if strategy == ChunkStrategy.FIXED:
        return fixed_size_chunks(text, chunk_size, overlap)
    return paragraph_chunks(text, chunk_size)
