"""
API routes for the RAG application with file upload support.
"""

import os
import time
import shutil
import logging
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File
from typing import List

from app.core.config import settings
from app.core.models import (
    AskRequest, AskResponse,
    IngestResponse,
    HealthResponse,
)
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.generator import RAGGenerator
from app.ingestion.ingest import build_index

logger = logging.getLogger(__name__)

router = APIRouter()

# Supported file types
ALLOWED_EXTENSIONS = {".txt", ".md", ".text", ".rst"}

# Upload directory
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ── Singletons (lazy-loaded) ─────────────────────────────────
_retriever: HybridRetriever | None = None
_reranker: Reranker | None = None
_generator: RAGGenerator | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
        _retriever.load()
    return _retriever


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        _reranker = Reranker.get_instance()
    return _reranker


def get_generator() -> RAGGenerator:
    global _generator
    if _generator is None:
        _generator = RAGGenerator()
    return _generator


# ── /upload ───────────────────────────────────────────────────

@router.post("/upload", response_model=IngestResponse)
async def upload_documents(files: List[UploadFile] = File(...)):
    """
    Upload one or more documents, ingest them, and build the search index.
    Supported formats: .txt, .md, .text, .rst
    """
    global _retriever

    if not files:
        raise HTTPException(400, "No files provided")

    saved_files = []

    for file in files:
        # Validate file extension
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                400,
                f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )

        # Save uploaded file
        dest = UPLOAD_DIR / file.filename
        try:
            content = await file.read()
            dest.write_bytes(content)
            saved_files.append(dest)
            logger.info(f"Saved upload: {file.filename} ({len(content):,} bytes)")
        except Exception as e:
            logger.exception(f"Failed to save {file.filename}")
            raise HTTPException(500, f"Failed to save {file.filename}: {e}")

    # Build index from all uploaded documents
    try:
        stats = build_index(docs_dir=UPLOAD_DIR)
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(500, f"Ingestion error: {e}")

    # Reload retriever with new index
    _retriever = HybridRetriever()
    _retriever.load()

    return IngestResponse(**stats)


# ── /upload/clear ─────────────────────────────────────────────

@router.delete("/upload/clear")
async def clear_uploads():
    """Remove all uploaded documents and clear the index."""
    global _retriever

    # Clear upload directory
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Clear index directory
    index_dir = Path(settings.index_dir)
    if index_dir.exists():
        shutil.rmtree(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

    # Reset retriever
    _retriever = HybridRetriever()

    return {"status": "cleared", "message": "All documents and index removed"}


# ── /upload/list ──────────────────────────────────────────────

@router.get("/upload/list")
async def list_uploads():
    """List all currently uploaded documents."""
    files = []
    if UPLOAD_DIR.exists():
        for f in sorted(UPLOAD_DIR.iterdir()):
            if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS:
                files.append({
                    "filename": f.name,
                    "size_bytes": f.stat().st_size,
                    "extension": f.suffix,
                })
    return {"documents": files, "total": len(files)}


# ── /ask ──────────────────────────────────────────────────────

@router.post("/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    """
    Main RAG endpoint:
      1. Hybrid retrieve (BM25 + vector)
      2. Cross-encoder rerank
      3. Generate cited answer with Claude
    """
    start = time.perf_counter()

    retriever = get_retriever()
    if not retriever.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="No documents uploaded yet. Please upload documents first.",
        )

    # Stage 1: Hybrid retrieval
    candidates = retriever.retrieve(req.question, top_k=req.top_k * 4)

    # Stage 2: Cross-encoder reranking (optional)
    if req.use_reranker and candidates:
        reranker = get_reranker()
        top_chunks = reranker.rerank(req.question, candidates, top_k=req.top_k)
    else:
        top_chunks = candidates[: req.top_k]

    # Stage 3: Generate cited answer
    generator = get_generator()
    try:
        answer, citations = generator.generate(req.question, top_chunks)
    except Exception as e:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=f"Generation error: {e}")

    elapsed = (time.perf_counter() - start) * 1000

    return AskResponse(
        answer=answer,
        citations=citations,
        sources=top_chunks,
        latency_ms=round(elapsed, 1),
    )


# ── /health ───────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """System health and index status."""
    retriever = get_retriever()
    return HealthResponse(
        status="healthy",
        index_loaded=retriever.is_loaded,
        total_chunks=retriever.total_chunks,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
    )