"""
Evaluation metrics for RAG quality:
  - Faithfulness: Is the answer grounded in retrieved context?
  - Relevance: Does the answer address the question?
  - Citation Accuracy: Do citations map correctly to supporting passages?
"""

import re
import logging
from sklearn.metrics.pairwise import cosine_similarity

from app.ingestion.embedder import Embedder

logger = logging.getLogger(__name__)


def faithfulness_score(
    answer: str,
    context_passages: list[str],
) -> float:
    """
    Measure how well the answer is grounded in provided context.
    Uses embedding similarity between answer sentences and context.

    Returns:
        Score between 0.0 and 1.0 (higher = more faithful)
    """
    if not answer.strip() or not context_passages:
        return 0.0

    embedder = Embedder.get_instance()

    # Split answer into sentences
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    sentences = [s for s in sentences if len(s.split()) > 3]

    if not sentences:
        return 1.0  # Trivially faithful if no real claims

    # Embed answer sentences and context passages
    sent_embeddings = embedder.embed_texts(sentences)
    ctx_embeddings = embedder.embed_texts(context_passages)

    # For each sentence, find max similarity to any context passage
    sim_matrix = cosine_similarity(sent_embeddings, ctx_embeddings)
    max_sims = sim_matrix.max(axis=1)

    # A sentence is "faithful" if similarity > threshold
    threshold = 0.5
    faithful_count = (max_sims >= threshold).sum()

    return float(faithful_count / len(sentences))


def relevance_score(
    question: str,
    answer: str,
) -> float:
    """
    Measure semantic relevance of the answer to the question.
    Uses embedding cosine similarity.

    Returns:
        Score between 0.0 and 1.0
    """
    if not question.strip() or not answer.strip():
        return 0.0

    embedder = Embedder.get_instance()
    q_emb = embedder.embed_texts([question])
    a_emb = embedder.embed_texts([answer])

    sim = cosine_similarity(q_emb, a_emb)[0][0]
    return float(max(0.0, min(1.0, sim)))


def citation_precision_recall(
    answer: str,
    expected_sources: list[str],
) -> tuple[float, float]:
    """
    Measure citation quality by comparing extracted citations
    against expected source references.

    Args:
        answer: Generated answer with [source:chunk] citations
        expected_sources: List of expected source filenames

    Returns:
        (precision, recall) tuple
    """
    # Extract cited sources from answer
    pattern = r"\[([^\]:]+):[^\]]+\]"
    cited_sources = set(re.findall(pattern, answer))

    expected_set = set(expected_sources)

    if not cited_sources and not expected_set:
        return 1.0, 1.0
    if not cited_sources:
        return 0.0, 0.0
    if not expected_set:
        return 0.0, 1.0

    correct = cited_sources & expected_set
    precision = len(correct) / len(cited_sources) if cited_sources else 0.0
    recall = len(correct) / len(expected_set) if expected_set else 0.0

    return precision, recall


def citation_f1(precision: float, recall: float) -> float:
    """Harmonic mean of citation precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)