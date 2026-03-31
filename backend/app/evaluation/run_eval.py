"""
Evaluation harness: runs the golden Q&A set through the full RAG pipeline
and produces a pass/fail report for CI gating.

Usage:
    python -m app.evaluation.run_eval [--golden-qa path] [--output report.json]
"""

import json
import sys
import time
import logging
from pathlib import Path

from app.core.config import settings
from app.core.models import EvalResult, EvalSummary
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import Reranker
from app.retrieval.generator import RAGGenerator
from app.evaluation.metrics import (
    faithfulness_score,
    relevance_score,
    citation_precision_recall,
    citation_f1,
)

logger = logging.getLogger(__name__)

GOLDEN_QA_PATH = Path(__file__).parent / "golden_qa.json"


def load_golden_qa(path: Path | None = None) -> list[dict]:
    """Load the ground-truth Q&A pairs."""
    qa_path = path or GOLDEN_QA_PATH
    with open(qa_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_evaluation(
    golden_qa_path: Path | None = None,
    output_path: Path | None = None,
) -> EvalSummary:
    """
    Execute end-to-end evaluation:
      1. For each golden Q&A pair:
         a. Run hybrid retrieval
         b. Rerank
         c. Generate answer
         d. Score faithfulness, relevance, citations
      2. Aggregate scores
      3. Check against CI thresholds
    """
    qa_pairs = load_golden_qa(golden_qa_path)
    logger.info(f"Loaded {len(qa_pairs)} golden Q&A pairs")

    # Initialise pipeline components
    retriever = HybridRetriever()
    retriever.load()

    if not retriever.is_loaded:
        logger.error("Index not loaded — run ingestion first")
        sys.exit(1)

    reranker = Reranker.get_instance()
    generator = RAGGenerator()

    results: list[EvalResult] = []
    start_time = time.perf_counter()

    for i, qa in enumerate(qa_pairs):
        question = qa["question"]
        expected = qa["expected_answer"]
        expected_sources = qa.get("expected_sources", [])

        logger.info(f"[{i+1}/{len(qa_pairs)}] Evaluating: {question[:60]}...")

        # ── Retrieve + Rerank + Generate ──────────────────────
        candidates = retriever.retrieve(question, top_k=settings.top_k_retrieve)
        reranked = reranker.rerank(question, candidates, top_k=settings.top_k_rerank)
        answer, citations = generator.generate(question, reranked)

        # ── Score ─────────────────────────────────────────────
        context_texts = [sc.chunk.text for sc in reranked]

        faith = faithfulness_score(answer, context_texts)
        relev = relevance_score(question, answer)
        c_prec, c_rec = citation_precision_recall(answer, expected_sources)
        c_f1 = citation_f1(c_prec, c_rec)

        passed = (
            faith >= settings.eval_faithfulness_threshold
            and relev >= settings.eval_relevance_threshold
            and c_f1 >= settings.eval_citation_threshold
        )

        result = EvalResult(
            question=question,
            expected_answer=expected,
            generated_answer=answer,
            faithfulness=round(faith, 4),
            relevance=round(relev, 4),
            citation_precision=round(c_prec, 4),
            citation_recall=round(c_rec, 4),
            passed=passed,
        )
        results.append(result)

        logger.info(
            f"  → faith={faith:.3f} relev={relev:.3f} "
            f"cite_f1={c_f1:.3f} {'✓' if passed else '✗'}"
        )

    # ── Aggregate ─────────────────────────────────────────────
    n = len(results)
    avg_faith = sum(r.faithfulness for r in results) / n if n else 0
    avg_relev = sum(r.relevance for r in results) / n if n else 0
    avg_cite = sum(
        citation_f1(r.citation_precision, r.citation_recall) for r in results
    ) / n if n else 0
    pass_rate = sum(1 for r in results if r.passed) / n if n else 0

    gate_passed = (
        avg_faith >= settings.eval_faithfulness_threshold
        and avg_relev >= settings.eval_relevance_threshold
        and avg_cite >= settings.eval_citation_threshold
    )

    summary = EvalSummary(
        total_questions=n,
        avg_faithfulness=round(avg_faith, 4),
        avg_relevance=round(avg_relev, 4),
        avg_citation_f1=round(avg_cite, 4),
        pass_rate=round(pass_rate, 4),
        gate_passed=gate_passed,
        results=results,
    )

    elapsed = time.perf_counter() - start_time

    # ── Report ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ASK MY DOCS — EVALUATION REPORT")
    print("=" * 60)
    print(f"  Questions evaluated : {n}")
    print(f"  Avg Faithfulness    : {avg_faith:.4f}  (threshold: {settings.eval_faithfulness_threshold})")
    print(f"  Avg Relevance       : {avg_relev:.4f}  (threshold: {settings.eval_relevance_threshold})")
    print(f"  Avg Citation F1     : {avg_cite:.4f}  (threshold: {settings.eval_citation_threshold})")
    print(f"  Pass Rate           : {pass_rate:.1%}")
    print(f"  Elapsed             : {elapsed:.1f}s")
    print(f"  CI Gate             : {'✓ PASSED' if gate_passed else '✗ FAILED'}")
    print("=" * 60 + "\n")

    # Save report
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(summary.model_dump(), f, indent=2)
        logger.info(f"Report saved to {output_path}")

    return summary


# ── CLI ───────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description="Run RAG evaluation pipeline")
    parser.add_argument("--golden-qa", type=str, default=None)
    parser.add_argument("--output", type=str, default="eval_report.json")
    args = parser.parse_args()

    summary = run_evaluation(
        golden_qa_path=Path(args.golden_qa) if args.golden_qa else None,
        output_path=Path(args.output),
    )

    # Exit with failure code if gate didn't pass (for CI)
    sys.exit(0 if summary.gate_passed else 1)