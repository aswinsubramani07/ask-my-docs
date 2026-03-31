"""
Centralised configuration — all tunables in one place.
Override any value via environment variables or a .env file.
"""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # ── API Keys ──────────────────────────────────────────────
    anthropic_api_key: str = ""

    # ── Paths ─────────────────────────────────────────────────
    index_dir: Path = Path("data/index")
    docs_dir: Path = Path("data/docs")

    # ── Embedding ─────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # ── Chunking ──────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Retrieval ─────────────────────────────────────────────
    bm25_weight: float = 0.4
    vector_weight: float = 0.6
    top_k_retrieve: int = 20
    top_k_rerank: int = 5

    # ── Reranker ──────────────────────────────────────────────
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Generation (Claude) ───────────────────────────────────
    llm_model: str = "claude-sonnet-4-5"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.1

    # ── Evaluation ────────────────────────────────────────────
    eval_faithfulness_threshold: float = 0.85
    eval_relevance_threshold: float = 0.80
    eval_citation_threshold: float = 0.75

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()