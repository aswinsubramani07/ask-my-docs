"""
Recursive text chunker that splits on natural boundaries
(paragraphs → sentences → words) while respecting token limits.
"""

import re
import uuid
import tiktoken
from app.core.config import settings
from app.core.models import Chunk, DocumentMeta


class RecursiveChunker:
    """Splits documents into overlapping, token-bounded chunks."""

    SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "]

    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def _token_len(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def _split_text(self, text: str, separators: list[str] | None = None) -> list[str]:
        """Recursively split text on the best available separator."""
        separators = separators or self.SEPARATORS
        if not separators:
            return [text]

        sep = separators[0]
        remaining_seps = separators[1:]
        splits = text.split(sep)
        chunks: list[str] = []
        current = ""

        for piece in splits:
            candidate = f"{current}{sep}{piece}" if current else piece
            if self._token_len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                # If this single piece exceeds limit, recurse deeper
                if self._token_len(piece) > self.chunk_size and remaining_seps:
                    chunks.extend(self._split_text(piece, remaining_seps))
                    current = ""
                else:
                    current = piece

        if current:
            chunks.append(current)
        return chunks

    def _add_overlap(self, chunks: list[str]) -> list[str]:
        """Add overlap by prepending tail of previous chunk."""
        if len(chunks) <= 1:
            return chunks

        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tokens = self.encoder.encode(chunks[i - 1])
            overlap_tokens = prev_tokens[-self.chunk_overlap :] if len(prev_tokens) > self.chunk_overlap else prev_tokens
            overlap_text = self.encoder.decode(overlap_tokens)
            overlapped.append(f"{overlap_text} {chunks[i]}")
        return overlapped

    def chunk_document(self, text: str, metadata: DocumentMeta) -> list[Chunk]:
        """Split a full document into Chunk objects."""
        # Clean whitespace
        text = re.sub(r"\r\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()

        raw_chunks = self._split_text(text)
        overlapped = self._add_overlap(raw_chunks)

        chunks = []
        char_offset = 0
        for i, chunk_text in enumerate(overlapped):
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue

            start = text.find(chunk_text[:50], max(0, char_offset - 100))
            if start == -1:
                start = char_offset

            chunk = Chunk(
                chunk_id=f"{metadata.doc_id}_chunk_{i:04d}",
                doc_id=metadata.doc_id,
                text=chunk_text,
                metadata=metadata,
                start_char=start,
                end_char=start + len(chunk_text),
            )
            chunks.append(chunk)
            char_offset = start + len(chunk_text) // 2

        return chunks