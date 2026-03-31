"""Tests for hybrid retrieval and citation parsing."""

import pytest
from app.core.models import Chunk, ScoredChunk, DocumentMeta
from app.retrieval.generator import _extract_citations, _build_context_block


@pytest.fixture
def sample_chunks():
    """Create sample scored chunks for testing."""
    meta1 = DocumentMeta(
        doc_id="doc1", filename="handbook.md", title="Handbook", source="handbook.md"
    )
    meta2 = DocumentMeta(
        doc_id="doc2", filename="faq.md", title="FAQ", source="faq.md"
    )
    return [
        ScoredChunk(
            chunk=Chunk(
                chunk_id="chunk_001",
                doc_id="doc1",
                text="The company was founded in 2019 by Jane Smith.",
                metadata=meta1,
            ),
            score=0.95,
        ),
        ScoredChunk(
            chunk=Chunk(
                chunk_id="chunk_002",
                doc_id="doc2",
                text="We support Visa, Mastercard, and PayPal payments.",
                metadata=meta2,
            ),
            score=0.88,
        ),
    ]


class TestCitationExtraction:
    def test_valid_citations_extracted(self, sample_chunks):
        """Valid citations matching actual chunks should be extracted."""
        answer = "Founded in 2019 [handbook.md:chunk_001]. Payments via Visa [faq.md:chunk_002]."
        citations = _extract_citations(answer, sample_chunks)
        assert len(citations) == 2
        assert citations[0].source_id == "handbook.md"
        assert citations[1].source_id == "faq.md"

    def test_hallucinated_citations_filtered(self, sample_chunks):
        """Citations referencing non-existent chunks should be filtered out."""
        answer = "Some claim [nonexistent.md:chunk_999]."
        citations = _extract_citations(answer, sample_chunks)
        assert len(citations) == 0

    def test_duplicate_citations_deduplicated(self, sample_chunks):
        """Same citation appearing twice should only be counted once."""
        answer = "Claim A [handbook.md:chunk_001]. Claim B [handbook.md:chunk_001]."
        citations = _extract_citations(answer, sample_chunks)
        assert len(citations) == 1

    def test_no_citations_in_answer(self, sample_chunks):
        """Answer without citations should return empty list."""
        answer = "This answer has no citations at all."
        citations = _extract_citations(answer, sample_chunks)
        assert len(citations) == 0


class TestContextBlock:
    def test_context_block_contains_metadata(self, sample_chunks):
        """Context block should include source filenames and chunk IDs."""
        block = _build_context_block(sample_chunks)
        assert "handbook.md" in block
        assert "chunk_001" in block
        assert "faq.md" in block

    def test_context_block_contains_text(self, sample_chunks):
        """Context block should include chunk text content."""
        block = _build_context_block(sample_chunks)
        assert "founded in 2019" in block
        assert "Visa" in block


class TestHybridRRF:
    def test_rrf_fusion_combines_rankings(self):
        """RRF should combine two rankings and return sorted results."""
        from app.retrieval.hybrid import HybridRetriever

        ranking_a = [(0, 1.0), (1, 0.8), (2, 0.6)]
        ranking_b = [(2, 1.0), (0, 0.5), (3, 0.3)]

        fused = HybridRetriever._rrf_fuse(
            rankings=[ranking_a, ranking_b],
            weights=[0.5, 0.5],
        )

        # Index 0 appears in both rankings, should score well
        fused_dict = dict(fused)
        assert 0 in fused_dict
        assert 2 in fused_dict
        # Index 0 is rank 1 in both → higher score
        assert fused_dict[0] > fused_dict[3]

    def test_rrf_handles_empty_rankings(self):
        """RRF with empty rankings should return empty results."""
        from app.retrieval.hybrid import HybridRetriever

        fused = HybridRetriever._rrf_fuse(rankings=[[], []], weights=[0.5, 0.5])
        assert fused == []