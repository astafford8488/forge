"""Tests for evaluation metrics."""

from __future__ import annotations

from forge.eval.metrics import compute_bleu, compute_rouge
from forge.eval.compare import ComparisonResult


class TestMetrics:
    def test_bleu_identical(self):
        preds = ["the cat sat on the mat"]
        refs = ["the cat sat on the mat"]
        scores = compute_bleu(preds, refs)
        assert scores["bleu_1"] > 0.9

    def test_bleu_different(self):
        preds = ["completely different text here"]
        refs = ["the cat sat on the mat"]
        scores = compute_bleu(preds, refs)
        assert scores["bleu_4"] < 0.1

    def test_rouge_identical(self):
        preds = ["the cat sat on the mat"]
        refs = ["the cat sat on the mat"]
        scores = compute_rouge(preds, refs)
        assert scores["rouge1"] > 0.9
        assert scores["rougeL"] > 0.9

    def test_rouge_partial_overlap(self):
        preds = ["the cat sat on the floor"]
        refs = ["the cat sat on the mat"]
        scores = compute_rouge(preds, refs)
        assert 0.5 < scores["rouge1"] < 1.0


class TestComparisonResult:
    def test_delta_calculation(self):
        r = ComparisonResult(metric="bleu", base_score=0.3, tuned_score=0.7)
        assert r.delta == pytest.approx(0.4)
        assert r.delta_pct == pytest.approx(133.33, rel=0.01)
        assert r.improved is True

    def test_perplexity_lower_is_better(self):
        r = ComparisonResult(metric="perplexity", base_score=8.0, tuned_score=4.0)
        assert r.improved is True  # Lower perplexity = better

    def test_perplexity_higher_is_worse(self):
        r = ComparisonResult(metric="perplexity", base_score=4.0, tuned_score=8.0)
        assert r.improved is False


# Need pytest import for approx
import pytest
