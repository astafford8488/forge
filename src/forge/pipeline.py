"""Full pipeline orchestration: data → train → eval → export."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console

from forge.config import ForgeConfig
from forge.data.loader import DataLoader
from forge.data.processor import DataProcessor
from forge.data.formatter import DataFormatter
from forge.data.tokenizer import TokenAnalyzer
from forge.training.lora import LoRATrainer
from forge.eval.benchmarks import Evaluator, BenchmarkSuite
from forge.deploy.export import ModelExporter
from forge.utils.logging import get_logger

console = Console()
logger = get_logger(__name__)


@dataclass
class PipelineResult:
    model_path: str = ""
    eval_scores: dict[str, float] = field(default_factory=dict)
    data_stats: dict[str, Any] = field(default_factory=dict)
    training_stats: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0
    stages_completed: list[str] = field(default_factory=list)


class Pipeline:
    """Orchestrates the full FORGE pipeline."""

    def __init__(self, config: ForgeConfig) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def run(self) -> PipelineResult:
        start = time.monotonic()
        result = PipelineResult()
        skip = set(self.config.skip_stages)

        console.rule("[bold blue]FORGE Pipeline Starting")
        logger.info("Pipeline config", model=self.config.base_model, method=self.config.method)

        # Stage 1: Data Loading
        if "data" not in skip:
            console.print("\n[bold]Stage 1/6: Loading Data[/bold]")
            loader = DataLoader()
            raw_data = await loader.load(self.config.dataset)
            console.print(f"  Loaded {len(raw_data)} samples")

            # Stage 2: Data Processing
            console.print("\n[bold]Stage 2/6: Processing Data[/bold]")
            processor = DataProcessor(
                dedup=self.config.dedup,
                min_length=self.config.min_length,
                max_length=self.config.max_length,
            )
            clean_data, stats = await processor.process(raw_data)
            result.data_stats = stats
            console.print(f"  {stats.get('original', 0)} → {stats.get('final', 0)} samples")
            result.stages_completed.extend(["data_load", "data_process"])

        # Stage 3: Formatting
        if "format" not in skip:
            console.print("\n[bold]Stage 3/6: Formatting Data[/bold]")
            formatter = DataFormatter(
                format_type=self.config.format,
                custom_template=self.config.custom_template,
            )
            formatted = formatter.format_dataset(clean_data)

            # Token analysis
            analyzer = TokenAnalyzer(self.config.base_model)
            token_stats = analyzer.analyze(formatted)
            console.print(f"  Avg tokens/sample: {token_stats.get('mean_length', 0):.0f}")
            console.print(f"  Max tokens: {token_stats.get('max_length', 0)}")
            result.stages_completed.append("format")

        # Stage 4: Training
        if "train" not in skip:
            console.print("\n[bold]Stage 4/6: Training ({method})[/bold]".format(
                method=self.config.method.value.upper()
            ))
            trainer = LoRATrainer(self.config)
            train_result = await trainer.train(formatted)
            result.training_stats = train_result
            result.stages_completed.append("train")

        # Stage 5: Evaluation
        if "eval" not in skip:
            console.print("\n[bold]Stage 5/6: Evaluating[/bold]")
            evaluator = Evaluator(
                model_path=str(self.output_dir / "checkpoints" / "final"),
                base_model=self.config.base_model,
            )
            eval_results = await evaluator.run(
                benchmarks=[BenchmarkSuite.PERPLEXITY, BenchmarkSuite.BLEU],
            )
            result.eval_scores = eval_results
            result.stages_completed.append("eval")

        # Stage 6: Export
        if "export" not in skip:
            console.print("\n[bold]Stage 6/6: Exporting Model[/bold]")
            exporter = ModelExporter(self.config)
            export_path = await exporter.export()
            result.model_path = str(export_path)
            result.stages_completed.append("export")

        result.duration_seconds = time.monotonic() - start
        console.rule("[bold green]Pipeline Complete")
        console.print(f"  Model: {result.model_path}")
        console.print(f"  Duration: {result.duration_seconds:.1f}s")

        # Save config alongside output
        self.config.to_yaml(self.output_dir / "forge_config.yaml")

        return result
