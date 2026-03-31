"""
Pydantic schemas shared across the application.
"""

from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional


# ── Document & Chunk ──────────────────────────────────────────

class DocumentMeta(BaseModel):
    doc_id: str
    filename: str
    title: str = ""
    source: str = ""


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    metadata: DocumentMeta
    start_char: int = 0
    end_char: int = 0


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float = 0.0
    retrieval_method: str = "hybrid"


# ── API Request / Response ────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool = True


class Citation(BaseModel):
    source_id: str          # e.g. "company_handbook.md"
    chunk_id: str           # e.g. "chunk_017"
    quote: str              # verbatim span from the chunk
    relevance: float = 0.0


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    sources: list[ScoredChunk]
    latency_ms: float


# ── Ingestion ─────────────────────────────────────────────────

class IngestRequest(BaseModel):
    docs_dir: Optional[str] = None


class IngestResponse(BaseModel):
    documents_processed: int
    chunks_created: int
    index_size: int


# ── Evaluation ────────────────────────────────────────────────

class EvalResult(BaseModel):
    question: str
    expected_answer: str
    generated_answer: str
    faithfulness: float
    relevance: float
    citation_precision: float
    citation_recall: float
    passed: bool


class EvalSummary(BaseModel):
    total_questions: int
    avg_faithfulness: float
    avg_relevance: float
    avg_citation_f1: float
    pass_rate: float
    gate_passed: bool
    results: list[EvalResult]


# ── Health ────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    total_chunks: int
    embedding_model: str
    reranker_model: str