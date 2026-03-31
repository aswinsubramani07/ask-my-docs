"""
Sentence-transformer embedding wrapper with batch encoding and caching.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from app.core.config import settings


class Embedder:
    """Wraps a sentence-transformer model for document/query embedding."""

    _instance: "Embedder | None" = None

    def __init__(self, model_name: str = settings.embedding_model):
        self.model = SentenceTransformer(model_name)
        self.dim = settings.embedding_dim

    @classmethod
    def get_instance(cls) -> "Embedder":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def embed_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode a list of texts → (N, dim) float32 array."""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query → (dim,) float32 array."""
        return self.embed_texts([query])[0]