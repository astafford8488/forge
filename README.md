<div align="center">

# FORGE

### End-to-End LLM Fine-Tuning Pipeline

[![CI](https://github.com/astafford8488/forge/actions/workflows/ci.yml/badge.svg)](https://github.com/astafford8488/forge/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**From raw data to deployed model in one pipeline.**

[Quick Start](#quick-start) | [Pipeline](#the-pipeline) | [Examples](#examples) | [CLI](#cli-reference)

</div>

---

## The Problem

Fine-tuning an LLM today means duct-taping together 6 different libraries, writing boilerplate for data formatting, guessing at LoRA hyperparameters, eyeballing loss curves, and then manually converting weights for serving. Every project starts from scratch.

## What FORGE Does

FORGE is a **single pipeline** that handles every stage from raw data to production deployment:

```
Raw Data → Clean → Format → Tokenize → Train (LoRA/QLoRA) → Evaluate → Export → Serve
```

Each stage is modular, configurable, and independently runnable. Use the full pipeline or just the pieces you need.

| Stage | What It Does |
|-------|-------------|
| **Data Loading** | Ingest from JSONL, CSV, Parquet, or Hugging Face datasets. Auto-detect format. |
| **Processing** | Deduplication (MinHash), quality filtering (perplexity, length, language), PII redaction. |
| **Formatting** | Convert to Alpaca, ShareGPT, ChatML, or custom Jinja2 templates. Validates structure. |
| **Tokenization** | Token distribution analysis, sequence length profiling, vocabulary coverage stats. |
| **Training** | LoRA and QLoRA via PEFT + Transformers. Gradient checkpointing, mixed precision, W&B logging. |
| **Evaluation** | Benchmark suite: perplexity, BLEU/ROUGE, task-specific accuracy, A/B comparison against base model. |
| **Export** | Merge adapters, quantize (GGUF/GPTQ/AWQ), push to Hugging Face Hub. |
| **Serving** | One-command deployment via vLLM or TGI, with a FastAPI inference endpoint included. |

## Quick Start

```bash
git clone https://github.com/astafford8488/forge.git
cd forge
pip install -e ".[dev]"
```

### Fine-Tune in 10 Lines

```python
from forge import ForgeConfig, Pipeline

config = ForgeConfig(
    base_model="meta-llama/Llama-3.1-8B-Instruct",
    dataset="your_data.jsonl",
    output_dir="./output/my-model",
    method="qlora",          # "lora" or "qlora"
    format="chatml",         # "alpaca", "sharegpt", "chatml", or custom
    num_epochs=3,
    learning_rate=2e-4,
)

pipeline = Pipeline(config)
result = await pipeline.run()  # Data → Train → Eval → Export

print(result.eval_scores)      # {"perplexity": 4.2, "bleu": 0.73, ...}
print(result.model_path)       # ./output/my-model/merged
```

### Or Use the CLI

```bash
# Full pipeline
forge run --model meta-llama/Llama-3.1-8B-Instruct \
          --data training_data.jsonl \
          --method qlora \
          --format chatml \
          --epochs 3

# Individual stages
forge data prepare --input raw_data.csv --output clean_data.jsonl
forge data analyze --input clean_data.jsonl    # Token stats, length distribution
forge train --config configs/qlora_default.yaml
forge eval --model ./output/my-model --benchmarks perplexity,bleu,rouge
forge export --model ./output/my-model --quantize gguf-q4
forge serve --model ./output/my-model/merged --port 8000
```

## The Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                      FORGE Pipeline                         │
│                                                             │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌─────────┐  │
│  │   Data   │──▶│  Format  │──▶│ Tokenize │──▶│  Train  │  │
│  │          │   │          │   │          │   │         │  │
│  │ Load     │   │ Alpaca   │   │ Analyze  │   │ LoRA    │  │
│  │ Clean    │   │ ShareGPT │   │ Profile  │   │ QLoRA   │  │
│  │ Dedup    │   │ ChatML   │   │ Validate │   │ PEFT    │  │
│  │ Filter   │   │ Custom   │   │          │   │ Mixed   │  │
│  └──────────┘   └──────────┘   └──────────┘   └────┬────┘  │
│                                                     │       │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐        │       │
│  │  Serve   │◀──│  Export  │◀──│   Eval   │◀───────┘       │
│  │          │   │          │   │          │                 │
│  │ vLLM     │   │ Merge    │   │ Perplex  │                 │
│  │ TGI      │   │ GGUF     │   │ BLEU     │                 │
│  │ FastAPI  │   │ GPTQ     │   │ ROUGE    │                 │
│  │          │   │ HF Push  │   │ Compare  │                 │
│  └──────────┘   └──────────┘   └──────────┘                 │
└─────────────────────────────────────────────────────────────┘
```

## Data Processing

FORGE doesn't just load data — it makes it training-ready:

```python
from forge.data import DataProcessor

processor = DataProcessor(
    dedup_strategy="minhash",     # Fuzzy dedup via MinHash LSH
    min_length=50,                 # Drop short samples
    max_length=4096,               # Truncate or drop long samples
    quality_threshold=0.7,         # Perplexity-based quality filter
    remove_pii=True,               # Redact emails, phones, SSNs
)

clean_data = await processor.process("raw_data.jsonl")
print(clean_data.stats)
# DataStats(original=50000, after_dedup=42000, after_filter=38500, removed_pii=127)
```

## Training Configuration

Every hyperparameter is configurable via YAML or Python:

```yaml
# configs/qlora_default.yaml
base_model: meta-llama/Llama-3.1-8B-Instruct
method: qlora

lora:
  rank: 64
  alpha: 128
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]

quantization:
  bits: 4
  type: nf4
  double_quant: true
  compute_dtype: bfloat16

training:
  epochs: 3
  batch_size: 4
  gradient_accumulation: 8
  learning_rate: 2e-4
  scheduler: cosine
  warmup_ratio: 0.03
  max_seq_length: 2048
  gradient_checkpointing: true
  mixed_precision: bf16

logging:
  wandb_project: forge-training
  log_steps: 10
  save_steps: 500
```

## Evaluation

Don't just train — *prove it worked*:

```python
from forge.eval import Evaluator, BenchmarkSuite

evaluator = Evaluator(
    model_path="./output/my-model/merged",
    base_model="meta-llama/Llama-3.1-8B-Instruct",  # For comparison
)

results = await evaluator.run(
    benchmarks=[BenchmarkSuite.PERPLEXITY, BenchmarkSuite.BLEU, BenchmarkSuite.ROUGE],
    test_data="test_split.jsonl",
)

print(results.summary())
# ┌────────────┬────────────┬────────────┬────────────┐
# │ Metric     │ Base Model │ Fine-Tuned │ Delta      │
# ├────────────┼────────────┼────────────┼────────────┤
# │ Perplexity │ 8.41       │ 4.23       │ -49.7%     │
# │ BLEU       │ 0.31       │ 0.73       │ +135.5%    │
# │ ROUGE-L    │ 0.44       │ 0.81       │ +84.1%     │
# └────────────┴────────────┴────────────┴────────────┘
```

## Project Structure

```
forge/
├── src/forge/
│   ├── config.py           # ForgeConfig + YAML loading
│   ├── pipeline.py         # Full pipeline orchestration
│   ├── cli.py              # CLI entry point (click)
│   ├── data/
│   │   ├── loader.py       # Multi-format data ingestion
│   │   ├── processor.py    # Dedup, filter, PII redaction
│   │   ├── formatter.py    # Chat template formatting
│   │   └── tokenizer.py    # Token analysis & profiling
│   ├── training/
│   │   ├── lora.py         # LoRA/QLoRA training loop
│   │   ├── callbacks.py    # W&B, checkpointing, early stop
│   │   └── checkpoints.py  # Checkpoint management
│   ├── eval/
│   │   ├── benchmarks.py   # Benchmark suite runner
│   │   ├── metrics.py      # Perplexity, BLEU, ROUGE
│   │   └── compare.py      # Base vs fine-tuned comparison
│   ├── deploy/
│   │   ├── export.py       # Merge adapters, quantize
│   │   ├── serve.py        # vLLM/TGI launcher
│   │   └── api.py          # FastAPI inference server
│   └── utils/
│       └── logging.py      # Structured logging
├── configs/                 # Default YAML configurations
├── examples/                # Domain-specific fine-tuning scripts
├── tests/                   # Test suite
└── .github/workflows/       # CI pipeline
```

## Examples

| Example | Domain | What It Shows |
|---------|--------|--------------|
| [`finetune_codegen.py`](examples/finetune_codegen.py) | Code Generation | Fine-tune on code instruction data with code-specific eval |
| [`finetune_medical.py`](examples/finetune_medical.py) | Medical Q&A | Domain adaptation with terminology-aware processing |

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
mypy src/forge/
ruff check src/ tests/
```

## Roadmap

- [ ] DPO / ORPO alignment training
- [ ] Multi-GPU training via DeepSpeed
- [ ] Synthetic data generation from base model
- [ ] Automatic hyperparameter search
- [ ] Training cost estimation
- [ ] Model merge (TIES, DARE, SLERP)

## License

MIT — see [LICENSE](LICENSE)
