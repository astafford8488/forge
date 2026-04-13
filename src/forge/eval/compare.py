"""Side-by-side comparison of base model vs fine-tuned model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from forge.eval.benchmarks import Evaluator, BenchmarkSuite
from forge.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ComparisonResult:
    metric: str
    base_score: float
    tuned_score: float

    @property
    def delta(self) -> float:
        return self.tuned_score - self.base_score

    @property
    def delta_pct(self) -> float:
        if self.base_score == 0:
            return 0.0
        return (self.delta / abs(self.base_score)) * 100

    @property
    def improved(self) -> bool:
        # For perplexity, lower is better
        if "perplexity" in self.metric.lower():
            return self.tuned_score < self.base_score
        return self.tuned_score > self.base_score


class ModelComparator:
    """Compare fine-tuned model against its base model."""

    def __init__(self, tuned_path: str, base_model: str) -> None:
        self.tuned_path = tuned_path
        self.base_model = base_model

    async def compare(
        self,
        benchmarks: list[BenchmarkSuite] | None = None,
        test_data: str | list[dict[str, str]] | None = None,
    ) -> list[ComparisonResult]:
        """Run benchmarks on both models and return comparison."""
        if benchmarks is None:
            benchmarks = [BenchmarkSuite.PERPLEXITY, BenchmarkSuite.BLEU]

        # Evaluate fine-tuned model
        tuned_eval = Evaluator(model_path=self.tuned_path)
        tuned_scores = await tuned_eval.run(benchmarks=benchmarks, test_data=test_data)

        # Evaluate base model
        base_eval = Evaluator(model_path=self.base_model)
        base_scores = await base_eval.run(benchmarks=benchmarks, test_data=test_data)

        # Build comparison
        results = []
        all_metrics = set(tuned_scores.keys()) | set(base_scores.keys())

        for metric in sorted(all_metrics):
            results.append(
                ComparisonResult(
                    metric=metric,
                    base_score=base_scores.get(metric, 0.0),
                    tuned_score=tuned_scores.get(metric, 0.0),
                )
            )

        return results

    def format_table(self, results: list[ComparisonResult]) -> str:
        """Format comparison as a rich table string."""
        header = f"| {'Metric':<12} | {'Base Model':<12} | {'Fine-Tuned':<12} | {'Delta':<12} |"
        sep = "+" + "-" * 14 + "+" + "-" * 14 + "+" + "-" * 14 + "+" + "-" * 14 + "+"
        lines = [sep, header, sep]

        for r in results:
            sign = "+" if r.delta >= 0 else ""
            delta_str = f"{sign}{r.delta_pct:.1f}%"
            marker = " *" if r.improved else ""
            lines.append(
                f"| {r.metric:<12} | {r.base_score:<12.4f} | {r.tuned_score:<12.4f} | {delta_str + marker:<12} |"
            )

        lines.append(sep)
        return "\n".join(lines)
