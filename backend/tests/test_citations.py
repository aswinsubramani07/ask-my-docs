"""Tests for evaluation metrics."""

import pytest
from app.evaluation.metrics import citation_precision_recall, citation_f1


class TestCitationMetrics:
    def test_perfect_citations(self):
        answer = "The policy states [handbook.md:chunk_001] clearly."
        prec, rec = citation_precision_recall(answer, ["handbook.md"])
        assert prec == 1.0
        assert rec == 1.0

    def test_missing_citations(self):
        answer = "The policy states something."
        prec, rec = citation_precision_recall(answer, ["handbook.md"])
        assert prec == 0.0
        assert rec == 0.0

    def test_extra_citations(self):
        answer = "Claim [a.md:c1] and [b.md:c2]."
        prec, rec = citation_precision_recall(answer, ["a.md"])
        assert prec == 0.5  # 1 correct out of 2 cited
        assert rec == 1.0   # 1 correct out of 1 expected

    def test_partial_recall(self):
        answer = "Only one source [a.md:c1]."
        prec, rec = citation_precision_recall(answer, ["a.md", "b.md"])
        assert prec == 1.0
        assert rec == 0.5

    def test_f1_calculation(self):
        assert citation_f1(1.0, 1.0) == 1.0
        assert citation_f1(0.0, 0.0) == 0.0
        assert abs(citation_f1(0.5, 1.0) - 0.6667) < 0.01

    def test_no_expected_sources(self):
        answer = "Some claim [a.md:c1]."
        prec, rec = citation_precision_recall(answer, [])
        assert rec == 1.0