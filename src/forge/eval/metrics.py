"""Evaluation metrics: perplexity, BLEU, ROUGE."""

from __future__ import annotations

import math
from typing import Any

import torch


def compute_perplexity(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    max_length: int = 2048,
    batch_size: int = 4,
) -> float:
    """Compute perplexity over a list of texts."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encodings = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        )

        input_ids = encodings["input_ids"].to(model.device)
        attention_mask = encodings["attention_mask"].to(model.device)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )

        # Count actual tokens (non-padding)
        num_tokens = attention_mask.sum().item()
        total_loss += outputs.loss.item() * num_tokens
        total_tokens += num_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
    return math.exp(avg_loss)


def compute_bleu(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute BLEU score using nltk."""
    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

    smoother = SmoothingFunction().method1

    # Tokenize
    pred_tokens = [p.split() for p in predictions]
    ref_tokens = [[r.split()] for r in references]

    bleu_1 = corpus_bleu(ref_tokens, pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smoother)
    bleu_2 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother)
    bleu_4 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)

    return {"bleu_1": bleu_1, "bleu_2": bleu_2, "bleu_4": bleu_4}


def compute_rouge(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute ROUGE scores."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    scores: dict[str, list[float]] = {"rouge1": [], "rouge2": [], "rougeL": []}

    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        for key in scores:
            scores[key].append(result[key].fmeasure)

    return {k: sum(v) / len(v) if v else 0.0 for k, v in scores.items()}
