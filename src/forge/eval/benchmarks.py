"""Benchmark suite runner for model evaluation."""

from __future__ import annotations

from enum import Enum
from typing import Any

from forge.utils.logging import get_logger

logger = get_logger(__name__)


class BenchmarkSuite(str, Enum):
    PERPLEXITY = "perplexity"
    BLEU = "bleu"
    ROUGE = "rouge"


class Evaluator:
    """Run evaluation benchmarks against a fine-tuned model."""

    def __init__(
        self,
        model_path: str,
        base_model: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.base_model = base_model
        self._model = None
        self._tokenizer = None

    def _load_model(self, path: str) -> tuple[Any, Any]:
        """Load model and tokenizer."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, device_map="auto"
        )
        return model, tokenizer

    async def run(
        self,
        benchmarks: list[BenchmarkSuite] | None = None,
        test_data: str | list[dict[str, str]] | None = None,
        num_samples: int = 200,
    ) -> dict[str, float]:
        """Run selected benchmarks and return scores."""
        if benchmarks is None:
            benchmarks = list(BenchmarkSuite)

        model, tokenizer = self._load_model(self.model_path)
        results: dict[str, float] = {}

        # Load test data if path provided
        samples = self._load_test_data(test_data, num_samples)

        for benchmark in benchmarks:
            logger.info("Running benchmark", benchmark=benchmark.value)

            match benchmark:
                case BenchmarkSuite.PERPLEXITY:
                    from forge.eval.metrics import compute_perplexity

                    texts = [s.get("text", s.get("output", "")) for s in samples]
                    ppl = compute_perplexity(model, tokenizer, texts)
                    results["perplexity"] = round(ppl, 4)

                case BenchmarkSuite.BLEU:
                    from forge.eval.metrics import compute_bleu

                    preds, refs = self._generate_predictions(model, tokenizer, samples)
                    bleu = compute_bleu(preds, refs)
                    results.update({k: round(v, 4) for k, v in bleu.items()})

                case BenchmarkSuite.ROUGE:
                    from forge.eval.metrics import compute_rouge

                    preds, refs = self._generate_predictions(model, tokenizer, samples)
                    rouge = compute_rouge(preds, refs)
                    results.update({k: round(v, 4) for k, v in rouge.items()})

        logger.info("Evaluation complete", results=results)
        return results

    def _generate_predictions(
        self,
        model: Any,
        tokenizer: Any,
        samples: list[dict[str, Any]],
    ) -> tuple[list[str], list[str]]:
        """Generate model predictions for comparison against references."""
        import torch

        predictions: list[str] = []
        references: list[str] = []

        for sample in samples:
            # Extract prompt and expected output
            prompt = sample.get("instruction", sample.get("prompt", ""))
            reference = sample.get("output", sample.get("completion", sample.get("text", "")))

            if not prompt or not reference:
                continue

            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.0,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            # Decode only the generated portion
            generated = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            predictions.append(generated.strip())
            references.append(reference.strip())

        return predictions, references

    def _load_test_data(
        self, source: str | list[dict[str, str]] | None, limit: int
    ) -> list[dict[str, Any]]:
        """Load test samples from file or use provided data."""
        if isinstance(source, list):
            return source[:limit]

        if isinstance(source, str):
            from forge.data.loader import DataLoader
            import asyncio

            loader = DataLoader()
            data = asyncio.get_event_loop().run_until_complete(loader.load(source))
            return data[:limit]

        return []

    def summary(self, results: dict[str, float]) -> str:
        """Format results as a comparison table."""
        lines = [
            "+" + "-" * 14 + "+" + "-" * 14 + "+",
            f"| {'Metric':<12} | {'Score':<12} |",
            "+" + "-" * 14 + "+" + "-" * 14 + "+",
        ]
        for metric, score in results.items():
            lines.append(f"| {metric:<12} | {score:<12} |")
        lines.append("+" + "-" * 14 + "+" + "-" * 14 + "+")
        return "\n".join(lines)
