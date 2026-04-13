"""Configuration management for the FORGE pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class TrainingMethod(str, Enum):
    LORA = "lora"
    QLORA = "qlora"


class DataFormat(str, Enum):
    ALPACA = "alpaca"
    SHAREGPT = "sharegpt"
    CHATML = "chatml"
    CUSTOM = "custom"


class QuantFormat(str, Enum):
    GGUF_Q4 = "gguf-q4"
    GGUF_Q8 = "gguf-q8"
    GPTQ = "gptq"
    AWQ = "awq"
    NONE = "none"


class LoRAConfig(BaseModel):
    rank: int = 64
    alpha: int = 128
    dropout: float = 0.05
    target_modules: list[str] = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]


class QuantizationConfig(BaseModel):
    bits: int = 4
    quant_type: str = "nf4"
    double_quant: bool = True
    compute_dtype: str = "bfloat16"


class TrainingParams(BaseModel):
    epochs: int = 3
    batch_size: int = 4
    gradient_accumulation: int = 8
    learning_rate: float = 2e-4
    scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    max_seq_length: int = 2048
    gradient_checkpointing: bool = True
    mixed_precision: str = "bf16"
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0


class LoggingConfig(BaseModel):
    wandb_project: str | None = None
    log_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500


class ForgeConfig(BaseModel):
    """Master configuration for the FORGE pipeline."""

    # Core
    base_model: str
    dataset: str
    output_dir: str = "./output"
    method: TrainingMethod = TrainingMethod.QLORA
    format: DataFormat = DataFormat.CHATML
    custom_template: str | None = None

    # Sub-configs
    lora: LoRAConfig = LoRAConfig()
    quantization: QuantizationConfig = QuantizationConfig()
    training: TrainingParams = TrainingParams()
    logging: LoggingConfig = LoggingConfig()

    # Data processing
    test_split: float = 0.1
    seed: int = 42
    dedup: bool = True
    min_length: int = 10
    max_length: int | None = None

    # Export
    merge_adapters: bool = True
    quantize_export: QuantFormat = QuantFormat.NONE
    push_to_hub: str | None = None

    # Pipeline control
    skip_stages: list[str] = []

    @classmethod
    def from_yaml(cls, path: str | Path) -> ForgeConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls(**raw)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, sort_keys=False)

    @property
    def num_epochs(self) -> int:
        return self.training.epochs

    @num_epochs.setter
    def num_epochs(self, value: int) -> None:
        self.training.epochs = value

    @property
    def learning_rate(self) -> float:
        return self.training.learning_rate

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        self.training.learning_rate = value
