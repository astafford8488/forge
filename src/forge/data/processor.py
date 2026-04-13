"""Data cleaning: deduplication, quality filtering, and PII redaction."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from forge.utils.logging import get_logger

logger = get_logger(__name__)

Sample = dict[str, Any]

# PII patterns
PII_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}


class DataProcessor:
    """Clean and filter training data."""

    def __init__(
        self,
        dedup: bool = True,
        min_length: int = 10,
        max_length: int | None = None,
        quality_threshold: float | None = None,
        remove_pii: bool = False,
    ) -> None:
        self.dedup = dedup
        self.min_length = min_length
        self.max_length = max_length
        self.quality_threshold = quality_threshold
        self.remove_pii = remove_pii

    async def process(self, data: list[Sample]) -> tuple[list[Sample], dict[str, Any]]:
        """Process data through all cleaning stages. Returns (cleaned_data, stats)."""
        original_count = len(data)
        stats: dict[str, Any] = {"original": original_count}

        # Stage 1: Deduplication
        if self.dedup:
            data = self._deduplicate(data)
            stats["after_dedup"] = len(data)
            logger.info("Dedup complete", removed=original_count - len(data))

        # Stage 2: Length filtering
        data = self._filter_length(data)
        stats["after_length_filter"] = len(data)

        # Stage 3: Quality filtering
        if self.quality_threshold is not None:
            data = self._filter_quality(data)
            stats["after_quality_filter"] = len(data)

        # Stage 4: PII redaction
        pii_count = 0
        if self.remove_pii:
            data, pii_count = self._redact_pii(data)
            stats["pii_redacted"] = pii_count

        stats["final"] = len(data)
        stats["removed_total"] = original_count - len(data)
        stats["removal_rate"] = (
            (original_count - len(data)) / original_count if original_count > 0 else 0
        )

        return data, stats

    def _deduplicate(self, data: list[Sample]) -> list[Sample]:
        """Remove exact and near-duplicate samples using content hashing."""
        seen: set[str] = set()
        unique: list[Sample] = []

        for sample in data:
            content = self._extract_text(sample)
            # Normalize whitespace for near-dedup
            normalized = " ".join(content.lower().split())
            content_hash = hashlib.sha256(normalized.encode()).hexdigest()

            if content_hash not in seen:
                seen.add(content_hash)
                unique.append(sample)

        return unique

    def _filter_length(self, data: list[Sample]) -> list[Sample]:
        """Filter samples by character length."""
        filtered = []
        for sample in data:
            text = self._extract_text(sample)
            length = len(text)

            if length < self.min_length:
                continue
            if self.max_length and length > self.max_length:
                continue
            filtered.append(sample)

        return filtered

    def _filter_quality(self, data: list[Sample]) -> list[Sample]:
        """Filter low-quality samples using heuristics."""
        filtered = []
        for sample in data:
            text = self._extract_text(sample)
            score = self._quality_score(text)
            if score >= (self.quality_threshold or 0):
                filtered.append(sample)
        return filtered

    def _quality_score(self, text: str) -> float:
        """Heuristic quality score based on text properties."""
        if not text.strip():
            return 0.0

        score = 1.0
        words = text.split()

        # Penalize very short content
        if len(words) < 5:
            score *= 0.3

        # Penalize high repetition
        unique_ratio = len(set(words)) / len(words) if words else 0
        if unique_ratio < 0.3:
            score *= 0.5

        # Penalize mostly uppercase
        upper_ratio = sum(1 for c in text if c.isupper()) / len(text) if text else 0
        if upper_ratio > 0.7:
            score *= 0.6

        # Penalize excessive special characters
        alnum_ratio = sum(1 for c in text if c.isalnum() or c.isspace()) / len(text) if text else 0
        if alnum_ratio < 0.5:
            score *= 0.4

        return score

    def _redact_pii(self, data: list[Sample]) -> tuple[list[Sample], int]:
        """Redact PII patterns from all text fields."""
        total_redacted = 0
        cleaned = []

        for sample in data:
            new_sample = {}
            for key, value in sample.items():
                if isinstance(value, str):
                    redacted, count = self._redact_text(value)
                    new_sample[key] = redacted
                    total_redacted += count
                else:
                    new_sample[key] = value
            cleaned.append(new_sample)

        return cleaned, total_redacted

    def _redact_text(self, text: str) -> tuple[str, int]:
        """Replace PII patterns with placeholders."""
        count = 0
        for pii_type, pattern in PII_PATTERNS.items():
            matches = pattern.findall(text)
            count += len(matches)
            text = pattern.sub(f"[{pii_type.upper()}_REDACTED]", text)
        return text, count

    def _extract_text(self, sample: Sample) -> str:
        """Extract the primary text content from a sample."""
        # Try common field names
        for field in ("text", "content", "output", "response", "instruction", "input"):
            if field in sample and isinstance(sample[field], str):
                return sample[field]

        # Try conversations format
        if "conversations" in sample:
            parts = []
            for msg in sample["conversations"]:
                if isinstance(msg, dict) and "value" in msg:
                    parts.append(msg["value"])
            return " ".join(parts)

        # Try messages format
        if "messages" in sample:
            parts = []
            for msg in sample["messages"]:
                if isinstance(msg, dict) and "content" in msg:
                    parts.append(msg["content"])
            return " ".join(parts)

        # Concatenate all string values
        return " ".join(str(v) for v in sample.values() if isinstance(v, str))
