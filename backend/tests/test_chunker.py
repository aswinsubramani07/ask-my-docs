"""Tests for the recursive text chunker."""

import pytest
from app.ingestion.chunker import RecursiveChunker
from app.core.models import DocumentMeta


@pytest.fixture
def chunker():
    return RecursiveChunker(chunk_size=50, chunk_overlap=10)


@pytest.fixture
def sample_meta():
    return DocumentMeta(
        doc_id="test_001",
        filename="test.md",
        title="Test Document",
        source="test.md",
    )


class TestRecursiveChunker:
    def test_short_text_single_chunk(self, chunker, sample_meta):
        """Short text should produce a single chunk."""
        text = "This is a short sentence."
        chunks = chunker.chunk_document(text, sample_meta)
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_long_text_multiple_chunks(self, chunker, sample_meta):
        """Long text should be split into multiple chunks."""
        paragraphs = [f"Paragraph {i}. " * 20 for i in range(5)]
        text = "\n\n".join(paragraphs)
        chunks = chunker.chunk_document(text, sample_meta)
        assert len(chunks) > 1

    def test_chunk_ids_are_unique(self, chunker, sample_meta):
        """Each chunk should have a unique ID."""
        text = "Sentence one. " * 100
        chunks = chunker.chunk_document(text, sample_meta)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_metadata_preserved(self, chunker, sample_meta):
        """Metadata should be preserved on all chunks."""
        text = "Some content. " * 50
        chunks = chunker.chunk_document(text, sample_meta)
        for chunk in chunks:
            assert chunk.metadata.doc_id == "test_001"
            assert chunk.metadata.filename == "test.md"

    def test_empty_text_no_chunks(self, chunker, sample_meta):
        """Empty text should produce no chunks."""
        chunks = chunker.chunk_document("", sample_meta)
        assert len(chunks) == 0

    def test_overlap_present(self, sample_meta):
        """Chunks should have overlapping content."""
        chunker = RecursiveChunker(chunk_size=30, chunk_overlap=10)
        text = "Alpha bravo charlie. " * 30
        chunks = chunker.chunk_document(text, sample_meta)
        if len(chunks) >= 2:
            # Check that second chunk starts with content from end of first
            first_words = set(chunks[0].text.split()[-5:])
            second_words = set(chunks[1].text.split()[:10])
            assert len(first_words & second_words) > 0