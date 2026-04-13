"""Multi-format data loading with auto-detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from forge.utils.logging import get_logger

logger = get_logger(__name__)

Sample = dict[str, Any]

SUPPORTED_EXTENSIONS = {".jsonl", ".json", ".csv", ".parquet", ".tsv"}


class DataLoader:
    """Load training data from various file formats or Hugging Face datasets."""

    async def load(self, source: str) -> list[Sample]:
        """Load data from a file path or HF dataset identifier."""
        path = Path(source)

        if path.exists():
            return self._load_file(path)

        # Treat as Hugging Face dataset
        return self._load_hf_dataset(source)

    def _load_file(self, path: Path) -> list[Sample]:
        ext = path.suffix.lower()
        logger.info("Loading file", path=str(path), format=ext)

        match ext:
            case ".jsonl":
                return self._load_jsonl(path)
            case ".json":
                return self._load_json(path)
            case ".csv":
                return self._load_csv(path)
            case ".tsv":
                return self._load_csv(path, delimiter="\t")
            case ".parquet":
                return self._load_parquet(path)
            case _:
                raise ValueError(
                    f"Unsupported format: {ext}. Supported: {SUPPORTED_EXTENSIONS}"
                )

    def _load_jsonl(self, path: Path) -> list[Sample]:
        samples = []
        with open(path, encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning("Skipping malformed line", line=line_num, error=str(e))
        return samples

    def _load_json(self, path: Path) -> list[Sample]:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "data" in data:
            return data["data"]
        raise ValueError("JSON must be an array or object with 'data' key")

    def _load_csv(self, path: Path, delimiter: str = ",") -> list[Sample]:
        import csv

        samples = []
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                samples.append(dict(row))
        return samples

    def _load_parquet(self, path: Path) -> list[Sample]:
        try:
            from datasets import Dataset

            ds = Dataset.from_parquet(str(path))
            return [dict(row) for row in ds]
        except ImportError:
            raise ImportError("Install 'datasets' to load Parquet files: pip install datasets")

    def _load_hf_dataset(self, dataset_id: str) -> list[Sample]:
        """Load from Hugging Face Hub."""
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Install 'datasets' for HF datasets: pip install datasets")

        logger.info("Loading HF dataset", dataset=dataset_id)

        # Handle dataset_id with optional config/split: "org/name:config:split"
        parts = dataset_id.split(":")
        name = parts[0]
        config = parts[1] if len(parts) > 1 else None
        split = parts[2] if len(parts) > 2 else "train"

        ds = load_dataset(name, config, split=split)
        return [dict(row) for row in ds]
