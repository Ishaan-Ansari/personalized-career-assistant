import re

import pytest

from src.ingestion.chunker import TextChunker
from src.ingestion.loader import Document


def squash(text):
    return re.sub(r"\s+", "", text)


def test_short_text_is_a_single_trimmed_chunk():
    assert TextChunker(100, 20).chunk_text("  Hello world.  ") == ["Hello world."]


@pytest.mark.parametrize("text", ["", "   \n\n  "])
def test_blank_text_yields_no_chunks(text):
    assert TextChunker(100, 20).chunk_text(text) == []


def test_chunks_respect_the_size_limit_and_lose_no_text_without_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 30 for i in range(12))

    chunks = TextChunker(chunk_size=200, chunk_overlap=0).chunk_text(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert squash("".join(chunks)) == squash(text)


def test_boundaries_fall_on_paragraph_breaks_before_anything_finer():
    a, b, c = "A" * 90, "B" * 90, "C" * 90

    assert TextChunker(200, 0).chunk_text(f"{a}\n\n{b}\n\n{c}") == [f"{a}\n\n{b}", c]


def test_a_long_paragraph_is_cut_at_sentence_ends():
    text = "First sentence here. Second sentence here. Third sentence here."

    assert TextChunker(45, 0).chunk_text(text) == [
        "First sentence here. Second sentence here.",
        "Third sentence here.",
    ]


def test_unbroken_text_is_hard_cut_at_the_limit():
    assert TextChunker(10, 0).chunk_text("x" * 25) == ["x" * 10, "x" * 10, "x" * 5]


def test_overlap_repeats_trailing_lines_of_the_previous_chunk():
    lines = [f"line {i:02d} " + "x" * 20 for i in range(12)]

    chunks = TextChunker(chunk_size=100, chunk_overlap=60).chunk_text("\n".join(lines))

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)
    for previous, following in zip(chunks, chunks[1:]):
        assert following.split("\n")[0] in previous.split("\n")
    assert squash(chunks[-1]).endswith(squash(lines[-1]))


def test_chunk_documents_add_positions_and_keep_the_document_metadata():
    metadata = {"source": "resume.txt", "doc_type": "resume"}
    documents = [
        Document(text="\n".join(f"line {i} " + "x" * 30 for i in range(10)), metadata=metadata),
        Document(text="   ", metadata={"source": "empty.txt"}),
    ]

    chunks = TextChunker(chunk_size=100, chunk_overlap=0).chunk_documents(documents)

    assert len(chunks) > 1
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert {chunk.metadata["chunk_count"] for chunk in chunks} == {len(chunks)}
    assert all(chunk.metadata["source"] == "resume.txt" for chunk in chunks)
    assert all(chunk.metadata["doc_type"] == "resume" and chunk.score is None for chunk in chunks)
    assert "chunk_index" not in metadata


@pytest.mark.parametrize("size, overlap", [(0, 0), (10, 10), (10, 11), (10, -1)])
def test_invalid_sizes_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        TextChunker(chunk_size=size, chunk_overlap=overlap)
