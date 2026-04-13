"""Tokenization analysis and sequence length profiling."""

from __future__ import annotations

from typing import Any

from forge.utils.logging import get_logger

logger = get_logger(__name__)


class TokenAnalyzer:
    """Analyze token distributions and sequence lengths for training data."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._tokenizer = None

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )
        return self._tokenizer

    def analyze(self, data: list[dict[str, str]]) -> dict[str, Any]:
        """Analyze token distribution across the dataset."""
        tokenizer = self._get_tokenizer()
        lengths: list[int] = []

        for sample in data:
            text = sample.get("text", "")
            tokens = tokenizer.encode(text)
            lengths.append(len(tokens))

        if not lengths:
            return {"count": 0}

        lengths.sort()
        total = len(lengths)

        stats = {
            "count": total,
            "total_tokens": sum(lengths),
            "mean_length": sum(lengths) / total,
            "median_length": lengths[total // 2],
            "min_length": lengths[0],
            "max_length": lengths[-1],
            "p90_length": lengths[int(total * 0.9)],
            "p95_length": lengths[int(total * 0.95)],
            "p99_length": lengths[int(total * 0.99)],
            "std_dev": self._std_dev(lengths),
        }

        # Length distribution buckets
        buckets = [128, 256, 512, 1024, 2048, 4096, 8192]
        distribution: dict[str, int] = {}
        for bucket in buckets:
            count = sum(1 for l in lengths if l <= bucket)
            distribution[f"<={bucket}"] = count

        stats["distribution"] = distribution

        # Vocabulary coverage
        vocab_stats = self._vocabulary_coverage(data, tokenizer)
        stats["vocabulary"] = vocab_stats

        logger.info(
            "Token analysis complete",
            samples=total,
            mean=f"{stats['mean_length']:.0f}",
            max=stats["max_length"],
        )

        return stats

    def recommend_max_length(self, data: list[dict[str, str]], coverage: float = 0.95) -> int:
        """Recommend max_seq_length to cover the given percentile of samples."""
        tokenizer = self._get_tokenizer()
        lengths = sorted(
            len(tokenizer.encode(s.get("text", ""))) for s in data
        )

        if not lengths:
            return 2048

        idx = int(len(lengths) * coverage)
        recommended = lengths[min(idx, len(lengths) - 1)]

        # Round up to nearest power of 2
        power = 1
        while power < recommended:
            power *= 2

        return power

    def _vocabulary_coverage(self, data: list[dict[str, str]], tokenizer: Any) -> dict[str, Any]:
        """Analyze how much of the tokenizer's vocabulary is used."""
        used_tokens: set[int] = set()
        for sample in data:
            text = sample.get("text", "")
            tokens = tokenizer.encode(text)
            used_tokens.update(tokens)

        vocab_size = tokenizer.vocab_size
        return {
            "vocab_size": vocab_size,
            "tokens_used": len(used_tokens),
            "coverage_pct": len(used_tokens) / vocab_size * 100 if vocab_size else 0,
        }

    @staticmethod
    def _std_dev(values: list[int]) -> float:
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance**0.5
