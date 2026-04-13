"""CLI entry point for FORGE."""

from __future__ import annotations

import asyncio

import click
from rich.console import Console

console = Console()


@click.group()
@click.version_option(package_name="forge-llm")
def main() -> None:
    """FORGE — End-to-End LLM Fine-Tuning Pipeline."""
    pass


@main.command()
@click.option("--model", "-m", required=True, help="Base model name or path")
@click.option("--data", "-d", required=True, help="Training data path or HF dataset")
@click.option("--output", "-o", default="./output", help="Output directory")
@click.option("--method", type=click.Choice(["lora", "qlora"]), default="qlora")
@click.option("--format", "fmt", type=click.Choice(["alpaca", "sharegpt", "chatml"]), default="chatml")
@click.option("--epochs", default=3, type=int)
@click.option("--lr", default=2e-4, type=float, help="Learning rate")
@click.option("--config", "config_path", default=None, help="YAML config file (overrides other flags)")
def run(
    model: str,
    data: str,
    output: str,
    method: str,
    fmt: str,
    epochs: int,
    lr: float,
    config_path: str | None,
) -> None:
    """Run the full pipeline: data → train → eval → export."""
    from forge.config import ForgeConfig
    from forge.pipeline import Pipeline

    if config_path:
        config = ForgeConfig.from_yaml(config_path)
    else:
        config = ForgeConfig(
            base_model=model,
            dataset=data,
            output_dir=output,
            method=method,
            format=fmt,
        )
        config.training.epochs = epochs
        config.training.learning_rate = lr

    pipeline = Pipeline(config)
    result = asyncio.run(pipeline.run())

    if result.eval_scores:
        console.print("\n[bold]Evaluation Results:[/bold]")
        for metric, score in result.eval_scores.items():
            console.print(f"  {metric}: {score}")


@main.group()
def data() -> None:
    """Data processing commands."""
    pass


@data.command("prepare")
@click.option("--input", "-i", "input_path", required=True)
@click.option("--output", "-o", "output_path", required=True)
@click.option("--dedup/--no-dedup", default=True)
@click.option("--min-length", default=10, type=int)
@click.option("--remove-pii", is_flag=True, default=False)
def data_prepare(
    input_path: str,
    output_path: str,
    dedup: bool,
    min_length: int,
    remove_pii: bool,
) -> None:
    """Clean and prepare training data."""
    import json
    from forge.data.loader import DataLoader
    from forge.data.processor import DataProcessor

    async def _run() -> None:
        loader = DataLoader()
        raw = await loader.load(input_path)
        console.print(f"Loaded {len(raw)} samples")

        processor = DataProcessor(dedup=dedup, min_length=min_length, remove_pii=remove_pii)
        clean, stats = await processor.process(raw)

        with open(output_path, "w", encoding="utf-8") as f:
            for sample in clean:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")

        console.print(f"Saved {len(clean)} samples to {output_path}")
        console.print(f"Stats: {stats}")

    asyncio.run(_run())


@data.command("analyze")
@click.option("--input", "-i", "input_path", required=True)
@click.option("--model", "-m", default="meta-llama/Llama-3.1-8B-Instruct")
def data_analyze(input_path: str, model: str) -> None:
    """Analyze token distribution in training data."""
    from forge.data.loader import DataLoader
    from forge.data.formatter import DataFormatter
    from forge.data.tokenizer import TokenAnalyzer

    async def _run() -> None:
        loader = DataLoader()
        raw = await loader.load(input_path)
        formatter = DataFormatter()
        formatted = formatter.format_dataset(raw)

        analyzer = TokenAnalyzer(model)
        stats = analyzer.analyze(formatted)

        console.print("\n[bold]Token Analysis:[/bold]")
        for key, value in stats.items():
            if key != "distribution" and key != "vocabulary":
                console.print(f"  {key}: {value}")

        if "distribution" in stats:
            console.print("\n[bold]Length Distribution:[/bold]")
            for bucket, count in stats["distribution"].items():
                console.print(f"  {bucket}: {count}/{stats['count']} ({count/stats['count']*100:.1f}%)")

    asyncio.run(_run())


@main.command()
@click.option("--config", "-c", required=True, help="Training config YAML")
def train(config: str) -> None:
    """Run training only."""
    from forge.config import ForgeConfig
    from forge.training.lora import LoRATrainer

    cfg = ForgeConfig.from_yaml(config)
    trainer = LoRATrainer(cfg)
    # Would need formatted data — simplified for CLI
    console.print(f"Training {cfg.base_model} with {cfg.method.value}")
    console.print("Use 'forge run' for the full pipeline.")


@main.command()
@click.option("--model", "-m", required=True, help="Model path to evaluate")
@click.option("--benchmarks", "-b", default="perplexity,bleu", help="Comma-separated benchmarks")
@click.option("--test-data", "-t", default=None, help="Test data path")
def eval(model: str, benchmarks: str, test_data: str | None) -> None:
    """Evaluate a model on benchmarks."""
    from forge.eval.benchmarks import Evaluator, BenchmarkSuite

    bench_list = [BenchmarkSuite(b.strip()) for b in benchmarks.split(",")]
    evaluator = Evaluator(model_path=model)
    results = asyncio.run(evaluator.run(benchmarks=bench_list, test_data=test_data))

    console.print("\n[bold]Results:[/bold]")
    for metric, score in results.items():
        console.print(f"  {metric}: {score}")


@main.command("export")
@click.option("--model", "-m", required=True, help="Model checkpoint path")
@click.option("--base", "-b", required=True, help="Base model name")
@click.option("--quantize", "-q", default="none", type=click.Choice(["none", "gguf-q4", "gguf-q8", "gptq", "awq"]))
@click.option("--push", default=None, help="HF Hub repo ID to push to")
def export_model(model: str, base: str, quantize: str, push: str | None) -> None:
    """Export and optionally quantize a trained model."""
    from forge.config import ForgeConfig
    from forge.deploy.export import ModelExporter

    config = ForgeConfig(base_model=base, dataset="", output_dir=model, quantize_export=quantize, push_to_hub=push)
    exporter = ModelExporter(config)
    path = asyncio.run(exporter.export())
    console.print(f"Exported to: {path}")


@main.command()
@click.option("--model", "-m", required=True, help="Model path to serve")
@click.option("--port", "-p", default=8000, type=int)
@click.option("--backend", type=click.Choice(["fastapi", "vllm", "tgi"]), default="fastapi")
def serve(model: str, port: int, backend: str) -> None:
    """Launch an inference server."""
    from forge.deploy.serve import ModelServer

    server = ModelServer(model_path=model, port=port)
    match backend:
        case "fastapi":
            server.serve_fastapi()
        case "vllm":
            server.serve_vllm()
        case "tgi":
            server.serve_tgi()


if __name__ == "__main__":
    main()
