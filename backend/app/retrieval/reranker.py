"""
Cross-encoder reranker: rescores (query, passage) pairs
with a fine-tuned cross-encoder model for precise relevance.
"""

import logging
from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.core.models import ScoredChunk

logger = logging.getLogger(__name__)


class Reranker:
    """Cross-encoder reranking of retrieved chunks."""

    _instance: "Reranker | None" = None

    def __init__(self, model_name: str = settings.reranker_model):
        logger.info(f"Loading cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name, max_length=512)

    @classmethod
    def get_instance(cls) -> "Reranker":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def rerank(
        self,
        query: str,
        chunks: list[ScoredChunk],
        top_k: int = settings.top_k_rerank,
    ) -> list[ScoredChunk]:
        """
        Rerank retrieved chunks using cross-encoder scores.

        Args:
            query: User question
            chunks: Candidate chunks from hybrid retrieval
            top_k: Number of top results to return

        Returns:
            Reranked and trimmed list of ScoredChunks
        """
        if not chunks:
            return []

        # Build (query, passage) pairs for cross-encoder
        pairs = [(query, chunk.chunk.text) for chunk in chunks]
        scores = self.model.predict(pairs, show_progress_bar=False)

        # Attach cross-encoder scores
        reranked = []
        for chunk, ce_score in zip(chunks, scores):
            reranked.append(
                ScoredChunk(
                    chunk=chunk.chunk,
                    score=float(ce_score),
                    retrieval_method="cross_encoder_reranked",
                )
            )

        # Sort by cross-encoder score (descending) and trim
        reranked.sort(key=lambda x: x.score, reverse=True)
        result = reranked[:top_k]

        logger.info(
            f"Reranked {len(chunks)} → {len(result)} chunks. "
            f"Top score: {result[0].score:.4f}" if result else "No results"
        )
        return result