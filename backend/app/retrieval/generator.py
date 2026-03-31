"""
Answer generator using Claude with strict citation enforcement.
Every factual claim must cite [source_id:chunk_id].
"""

import re
import json
import logging
from anthropic import Anthropic

from app.core.config import settings
from app.core.models import ScoredChunk, Citation

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are a precise document Q&A assistant. Your ONLY source of truth is the \
provided context passages. Follow these rules strictly:

1. ONLY use information from the provided context passages.
2. EVERY factual claim MUST include a citation in the format [source:chunk_id].
3. If the context does not contain enough information to answer, say so explicitly.
4. Do NOT hallucinate or add information beyond what the context provides.
5. When multiple passages support a claim, cite all relevant ones.
6. Use direct quotes from passages when precision matters, with citations.
7. Structure your answer clearly with paragraphs for complex questions.

Citation format: [filename:chunk_id]
Example: "The company was founded in 2019 [handbook.md:chunk_0003]."
"""


def _build_context_block(chunks: list[ScoredChunk]) -> str:
    """Format retrieved chunks into a numbered context block."""
    lines = []
    for i, sc in enumerate(chunks):
        meta = sc.chunk.metadata
        lines.append(
            f"--- PASSAGE {i+1} ---\n"
            f"Source: {meta.filename}\n"
            f"Chunk ID: {sc.chunk.chunk_id}\n"
            f"Relevance Score: {sc.score:.4f}\n"
            f"\n{sc.chunk.text}\n"
        )
    return "\n".join(lines)


def _extract_citations(answer: str, chunks: list[ScoredChunk]) -> list[Citation]:
    """
    Parse [filename:chunk_id] citations from the generated answer.
    Cross-reference with actual provided chunks to filter hallucinated citations.
    """
    # Build lookup of valid chunk references
    valid_refs: dict[str, ScoredChunk] = {}
    for sc in chunks:
        key = f"{sc.chunk.metadata.filename}:{sc.chunk.chunk_id}"
        valid_refs[key] = sc

    # Extract citation patterns
    pattern = r"\[([^\]]+?):([^\]]+?)\]"
    matches = re.findall(pattern, answer)

    citations = []
    seen = set()
    for filename, chunk_id in matches:
        key = f"{filename.strip()}:{chunk_id.strip()}"
        if key in valid_refs and key not in seen:
            sc = valid_refs[key]
            # Extract a short quote around the citation
            quote = sc.chunk.text[:150].strip()
            citations.append(
                Citation(
                    source_id=filename.strip(),
                    chunk_id=chunk_id.strip(),
                    quote=quote,
                    relevance=sc.score,
                )
            )
            seen.add(key)

    return citations


class RAGGenerator:
    """Generates cited answers using Claude + retrieved context."""

    def __init__(self):
        self.client = Anthropic(api_key=settings.anthropic_api_key)

    def generate(
        self,
        question: str,
        chunks: list[ScoredChunk],
    ) -> tuple[str, list[Citation]]:
        """
        Generate an answer with enforced citations.

        Returns:
            (answer_text, list_of_citations)
        """
        if not chunks:
            return (
                "I could not find any relevant information in the documents to answer your question.",
                [],
            )

        context = _build_context_block(chunks)

        user_message = (
            f"Context passages:\n\n{context}\n\n"
            f"---\n\n"
            f"Question: {question}\n\n"
            f"Provide a comprehensive answer using ONLY the context above. "
            f"Cite every claim with [filename:chunk_id] format."
        )

        response = self.client.messages.create(
            model=settings.llm_model,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        answer = response.content[0].text

        # Extract and validate citations
        citations = _extract_citations(answer, chunks)

        # Log citation coverage
        total_claims = len(re.findall(r"\[.+?:.+?\]", answer))
        valid_cites = len(citations)
        logger.info(
            f"Generated answer: {len(answer)} chars, "
            f"{total_claims} citation refs, {valid_cites} validated"
        )

        return answer, citations