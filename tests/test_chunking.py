import pytest

from app.chunking import fixed_size_chunks, paragraph_chunks


def test_fixed_size_chunks_have_overlap() -> None:
    text = "abcdefghij" * 10
    chunks = fixed_size_chunks(text, chunk_size=30, overlap=10)

    assert all(len(c) <= 30 for c in chunks)
    assert chunks[0][-10:] == chunks[1][:10]
    assert chunks[-1].endswith(text[-5:])


def test_fixed_size_short_text_is_one_chunk() -> None:
    assert fixed_size_chunks("hello world", chunk_size=100, overlap=10) == ["hello world"]


def test_fixed_size_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        fixed_size_chunks("some text", chunk_size=10, overlap=10)


def test_paragraph_chunks_keep_paragraphs_together() -> None:
    text = "First paragraph here.\n\nSecond paragraph here.\n\nThird one."
    chunks = paragraph_chunks(text, max_chunk_size=50)

    assert chunks == ["First paragraph here.\n\nSecond paragraph here.", "Third one."]


def test_paragraph_chunks_split_long_paragraph_by_sentence() -> None:
    sentence = "This is a sentence of about forty chars."
    text = " ".join([sentence] * 5)
    chunks = paragraph_chunks(text, max_chunk_size=90)

    assert len(chunks) == 3
    assert all(len(c) <= 90 for c in chunks)
    assert all(c.endswith(".") for c in chunks)
