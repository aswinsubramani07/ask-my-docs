"""
Hybrid retrieval engine combining BM25 (sparse) + FAISS (dense)
via Reciprocal Rank Fusion (RRF).
"""

import json
import pickle
import logging
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.core.config import settings
from app.core.models import Chunk, ScoredChunk
from app.ingestion.embedder import Embedder

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Two-stage retrieval:
      1. BM25 (keyword match) + FAISS (semantic similarity)
      2. Reciprocal Rank Fusion to combine rankings
    """

    def __init__(self, index_dir: Path | None = None):
        self.index_dir = Path(index_dir or settings.index_dir)
        self._faiss_index: faiss.Index | None = None
        self._bm25: BM25Okapi | None = None
        self._chunks: list[Chunk] = []
        self._loaded = False

    def load(self) -> None:
        """Load pre-built indices from disk."""
        if self._loaded:
            return

        idx_path = self.index_dir / "faiss.index"
        chunks_path = self.index_dir / "chunks.json"
        bm25_path = self.index_dir / "bm25_corpus.pkl"

        if not all(p.exists() for p in [idx_path, chunks_path, bm25_path]):
            logger.warning("Index files not found — run ingestion first.")
            return

        # FAISS
        self._faiss_index = faiss.read_index(str(idx_path))
        logger.info(f"FAISS index loaded: {self._faiss_index.ntotal} vectors")

        # Chunks metadata
        with open(chunks_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self._chunks = [Chunk(**c) for c in raw]

        # BM25
        with open(bm25_path, "rb") as f:
            corpus = pickle.load(f)
        self._bm25 = BM25Okapi(corpus)

        self._loaded = True
        logger.info(f"Hybrid retriever ready ({len(self._chunks)} chunks)")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    # ── Vector Search ─────────────────────────────────────────

    def _vector_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return (chunk_index, score) pairs from FAISS."""
        embedder = Embedder.get_instance()
        q_vec = embedder.embed_query(query).reshape(1, -1)
        scores, indices = self._faiss_index.search(q_vec, top_k)
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]

    # ── BM25 Search ───────────────────────────────────────────

    def _bm25_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return (chunk_index, score) pairs from BM25."""
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

    # ── Reciprocal Rank Fusion ────────────────────────────────

    @staticmethod
    def _rrf_fuse(
        rankings: list[list[tuple[int, float]]],
        weights: list[float],
        k: int = 60,
    ) -> list[tuple[int, float]]:
        """
        Reciprocal Rank Fusion: score(d) = Σ w_i / (k + rank_i(d))
        Returns sorted (index, fused_score) pairs.
        """
        fused: dict[int, float] = {}
        for ranking, weight in zip(rankings, weights):
            for rank, (idx, _score) in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + weight / (k + rank + 1)
        return sorted(fused.items(), key=lambda x: x[1], reverse=True)

    # ── Public API ────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = settings.top_k_retrieve,
        bm25_weight: float = settings.bm25_weight,
        vector_weight: float = settings.vector_weight,
    ) -> list[ScoredChunk]:
        """
        Hybrid retrieval: BM25 + vector → RRF fusion → top_k results.
        """
        self.load()

        if not self._chunks:
            return []

        # Retrieve from both engines
        vec_results = self._vector_search(query, top_k * 2)
        bm25_results = self._bm25_search(query, top_k * 2)

        # Fuse rankings
        fused = self._rrf_fuse(
            rankings=[bm25_results, vec_results],
            weights=[bm25_weight, vector_weight],
        )

        # Build scored chunks
        scored = []
        for idx, score in fused[:top_k]:
            if 0 <= idx < len(self._chunks):
                scored.append(
                    ScoredChunk(
                        chunk=self._chunks[idx],
                        score=score,
                        retrieval_method="hybrid_rrf",
                    )
                )

        logger.info(
            f"Retrieved {len(scored)} chunks for query: '{query[:60]}...' "
            f"(BM25: {len(bm25_results)}, Vec: {len(vec_results)})"
        )
        return scored