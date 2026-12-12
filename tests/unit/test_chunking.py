import pytest

from kinetic_rag_demo.application.chunking import TextChunker


def test_split_creates_overlapping_chunks() -> None:
    chunker = TextChunker(chunk_size=6, chunk_overlap=2)

    chunks = chunker.split("0123456789", source="doc.md")

    assert len(chunks) == 2
    assert chunks[0].content == "012345"
    assert chunks[0].chunk_id == "doc.md::c0"
    assert chunks[1].content == "456789"
    assert chunks[1].chunk_id == "doc.md::c1"


def test_split_returns_empty_list_for_blank_text() -> None:
    chunker = TextChunker(chunk_size=6, chunk_overlap=2)

    chunks = chunker.split("   \n   ", source="doc.md")

    assert chunks == []


def test_init_raises_error_when_overlap_ge_chunk_size() -> None:
    with pytest.raises(ValueError):
        TextChunker(chunk_size=10, chunk_overlap=10)
