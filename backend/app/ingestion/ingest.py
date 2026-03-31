"""
Ingestion pipeline: load documents -> chunk -> embed -> build FAISS + BM25 indices.

Usage:
    python -m app.ingestion.ingest --docs-dir ../sample_docs
"""

import json
import pickle
import hashlib
import logging
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import chardet

from app.core.config import settings
from app.core.models import Chunk, DocumentMeta
from app.ingestion.chunker import RecursiveChunker
from app.ingestion.embedder import Embedder

logger = logging.getLogger(__name__)


SUPPORTED_EXTENSIONS = {".txt", ".md", ".text", ".rst"}


def _read_file(path: Path) -> str:
    """Read a text file with auto-detected encoding."""
    raw = path.read_bytes()
    detected = chardet.detect(raw)
    encoding = detected.get("encoding", "utf-8") or "utf-8"
    return raw.decode(encoding, errors="replace")


def _doc_id(path: Path) -> str:
    """Deterministic document ID from file path."""
    return hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]


def load_documents(docs_dir: Path) -> list[tuple[DocumentMeta, str]]:
    """Scan a directory and load all supported documents."""
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    documents = []
    for fpath in sorted(docs_dir.rglob("*")):
        if fpath.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if fpath.name.startswith("."):
            continue

        text = _read_file(fpath)
        if not text.strip():
            logger.warning(f"Skipping empty file: {fpath}")
            continue

        meta = DocumentMeta(
            doc_id=_doc_id(fpath),
            filename=fpath.name,
            title=fpath.stem.replace("_", " ").replace("-", " ").title(),
            source=str(fpath.relative_to(docs_dir)),
        )
        documents.append((meta, text))
        logger.info(f"Loaded: {fpath.name} ({len(text):,} chars)")

    return documents


def build_index(
    docs_dir: Optional[Path] = None,
    index_dir: Optional[Path] = None,
) -> dict:
    """
    Full ingestion pipeline:
      1. Load documents
      2. Chunk them
      3. Embed chunks
      4. Build FAISS vector index
      5. Save BM25 corpus + metadata
    """
    docs_dir = Path(docs_dir or settings.docs_dir)
    index_dir = Path(index_dir or settings.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load
    documents = load_documents(docs_dir)
    logger.info(f"Loaded {len(documents)} documents")

    # Step 2: Chunk
    chunker = RecursiveChunker()
    all_chunks: list[Chunk] = []
    for meta, text in documents:
        chunks = chunker.chunk_document(text, meta)
        all_chunks.extend(chunks)
    logger.info(f"Created {len(all_chunks)} chunks")

    # Step 3: Embed
    embedder = Embedder.get_instance()
    texts = [c.text for c in all_chunks]
    embeddings = embedder.embed_texts(texts)
    logger.info(f"Generated embeddings: {embeddings.shape}")

    # Step 4: FAISS Index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(index_dir / "faiss.index"))
    logger.info(f"FAISS index saved ({index.ntotal} vectors)")

    # Step 5: Save metadata + BM25 corpus
    chunk_data = [c.model_dump() for c in all_chunks]
    with open(index_dir / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunk_data, f, indent=2)

    bm25_corpus = [text.lower().split() for text in texts]
    with open(index_dir / "bm25_corpus.pkl", "wb") as f:
        pickle.dump(bm25_corpus, f)

    stats = {
        "documents_processed": len(documents),
        "chunks_created": len(all_chunks),
        "index_size": index.ntotal,
    }

    with open(index_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Ingestion complete: {stats}")
    return stats


# CLI entrypoint
if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description="Ingest documents into RAG index")
    parser.add_argument("--docs-dir", type=str, default=str(settings.docs_dir))
    parser.add_argument("--index-dir", type=str, default=str(settings.index_dir))
    args = parser.parse_args()

    build_index(docs_dir=Path(args.docs_dir), index_dir=Path(args.index_dir))