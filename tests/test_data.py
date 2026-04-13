"""Tests for data loading, processing, and formatting."""

from __future__ import annotations

import json
import pytest
from pathlib import Path

from forge.data.loader import DataLoader
from forge.data.processor import DataProcessor
from forge.data.formatter import DataFormatter
from forge.config import DataFormat


@pytest.fixture
def sample_jsonl(tmp_path: Path) -> Path:
    data = [
        {"instruction": "What is Python?", "output": "Python is a programming language."},
        {"instruction": "What is Python?", "output": "Python is a programming language."},  # dup
        {"instruction": "Hi", "output": "H"},  # too short
        {"instruction": "Explain machine learning", "output": "Machine learning is a subset of AI that enables systems to learn from data."},
    ]
    path = tmp_path / "data.jsonl"
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    return path


@pytest.fixture
def sample_messages() -> list[dict]:
    return [
        {
            "messages": [
                {"role": "user", "content": "What is AI?"},
                {"role": "assistant", "content": "Artificial intelligence is the simulation of human intelligence by machines."},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there! How can I help you?"},
            ]
        },
    ]


class TestDataLoader:
    @pytest.mark.asyncio
    async def test_load_jsonl(self, sample_jsonl: Path):
        loader = DataLoader()
        data = await loader.load(str(sample_jsonl))
        assert len(data) == 4
        assert data[0]["instruction"] == "What is Python?"

    @pytest.mark.asyncio
    async def test_load_nonexistent_raises(self):
        loader = DataLoader()
        with pytest.raises(ValueError):
            await loader.load("nonexistent.xyz")


class TestDataProcessor:
    @pytest.mark.asyncio
    async def test_deduplication(self):
        data = [
            {"text": "Hello world"},
            {"text": "Hello world"},
            {"text": "Different text"},
        ]
        processor = DataProcessor(dedup=True, min_length=1)
        clean, stats = await processor.process(data)
        assert stats["after_dedup"] == 2

    @pytest.mark.asyncio
    async def test_length_filtering(self):
        data = [
            {"text": "Short"},
            {"text": "This is a longer piece of text that should pass the filter."},
        ]
        processor = DataProcessor(dedup=False, min_length=20)
        clean, stats = await processor.process(data)
        assert len(clean) == 1

    @pytest.mark.asyncio
    async def test_pii_redaction(self):
        data = [{"text": "Contact me at user@example.com or 555-123-4567"}]
        processor = DataProcessor(dedup=False, min_length=1, remove_pii=True)
        clean, stats = await processor.process(data)
        assert "[EMAIL_REDACTED]" in clean[0]["text"]
        assert "[PHONE_REDACTED]" in clean[0]["text"]
        assert stats["pii_redacted"] == 2

    @pytest.mark.asyncio
    async def test_quality_filtering(self):
        data = [
            {"text": "A SINGLE UPPERCASE SHORT"},
            {"text": "This is a well-written paragraph with varied vocabulary and good structure."},
        ]
        processor = DataProcessor(dedup=False, min_length=1, quality_threshold=0.5)
        clean, stats = await processor.process(data)
        assert len(clean) == 1


class TestDataFormatter:
    def test_alpaca_format(self):
        formatter = DataFormatter(format_type=DataFormat.ALPACA)
        sample = {"instruction": "What is AI?", "output": "AI is..."}
        text = formatter.format_sample(sample)
        assert "### Instruction:" in text
        assert "### Response:" in text

    def test_chatml_format(self, sample_messages):
        formatter = DataFormatter(format_type=DataFormat.CHATML)
        result = formatter.format_dataset(sample_messages)
        assert len(result) == 2
        assert "<|im_start|>" in result[0]["text"]

    def test_sharegpt_normalization(self):
        formatter = DataFormatter(format_type=DataFormat.CHATML)
        sample = {
            "conversations": [
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi!"},
            ]
        }
        text = formatter.format_sample(sample)
        assert "Hello" in text
        assert "Hi!" in text

    def test_validate_dataset(self):
        formatter = DataFormatter(format_type=DataFormat.ALPACA)
        data = [
            {"instruction": "Good", "output": "OK"},
            {"wrong_field": "Bad"},
        ]
        report = formatter.validate_dataset(data)
        assert report["valid_samples"] == 1
        assert report["invalid_samples"] == 1
