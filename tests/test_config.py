"""Tests for configuration management."""

from __future__ import annotations

import pytest
from pathlib import Path

from forge.config import ForgeConfig, TrainingMethod, DataFormat


class TestForgeConfig:
    def test_default_values(self):
        config = ForgeConfig(base_model="test/model", dataset="data.jsonl")
        assert config.method == TrainingMethod.QLORA
        assert config.format == DataFormat.CHATML
        assert config.training.epochs == 3
        assert config.lora.rank == 64

    def test_from_yaml(self, tmp_path: Path):
        yaml_content = """
base_model: meta-llama/Llama-3.1-8B-Instruct
dataset: data.jsonl
method: lora
format: alpaca
training:
  epochs: 5
  learning_rate: 0.001
lora:
  rank: 32
"""
        path = tmp_path / "config.yaml"
        path.write_text(yaml_content)

        config = ForgeConfig.from_yaml(path)
        assert config.base_model == "meta-llama/Llama-3.1-8B-Instruct"
        assert config.method == TrainingMethod.LORA
        assert config.training.epochs == 5
        assert config.lora.rank == 32

    def test_to_yaml_roundtrip(self, tmp_path: Path):
        config = ForgeConfig(
            base_model="test/model",
            dataset="data.jsonl",
            method="qlora",
        )
        path = tmp_path / "output.yaml"
        config.to_yaml(path)

        loaded = ForgeConfig.from_yaml(path)
        assert loaded.base_model == config.base_model
        assert loaded.method == config.method

    def test_convenience_properties(self):
        config = ForgeConfig(base_model="test/model", dataset="data.jsonl")
        config.num_epochs = 10
        assert config.training.epochs == 10
        config.learning_rate = 1e-5
        assert config.training.learning_rate == 1e-5
