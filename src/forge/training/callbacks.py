"""Training callbacks for logging, checkpointing, and early stopping."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from forge.utils.logging import get_logger

if TYPE_CHECKING:
    from forge.config import ForgeConfig

logger = get_logger(__name__)


class ForgeProgressCallback(TrainerCallback):
    """Rich progress logging with ETA and loss tracking."""

    def __init__(self) -> None:
        self._best_loss: float = float("inf")
        self._loss_history: list[float] = []

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs is None:
            return

        loss = logs.get("loss")
        if loss is not None:
            self._loss_history.append(loss)
            if loss < self._best_loss:
                self._best_loss = loss

        step = state.global_step
        total = state.max_steps
        pct = (step / total * 100) if total > 0 else 0

        logger.info(
            "Training step",
            step=f"{step}/{total}",
            progress=f"{pct:.1f}%",
            loss=f"{loss:.4f}" if loss else None,
            lr=f"{logs.get('learning_rate', 0):.2e}",
            epoch=f"{logs.get('epoch', 0):.2f}",
        )

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if metrics:
            eval_loss = metrics.get("eval_loss", 0)
            logger.info(
                "Evaluation",
                step=state.global_step,
                eval_loss=f"{eval_loss:.4f}",
            )

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        logger.info(
            "Training finished",
            total_steps=state.global_step,
            best_loss=f"{self._best_loss:.4f}",
        )


class EarlyStoppingCallback(TrainerCallback):
    """Stop training if eval loss doesn't improve for N evaluations."""

    def __init__(self, patience: int = 3, min_delta: float = 0.001) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self._best_loss: float = float("inf")
        self._wait: int = 0

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if metrics is None:
            return

        eval_loss = metrics.get("eval_loss", float("inf"))

        if eval_loss < self._best_loss - self.min_delta:
            self._best_loss = eval_loss
            self._wait = 0
        else:
            self._wait += 1
            if self._wait >= self.patience:
                logger.info(
                    "Early stopping triggered",
                    patience=self.patience,
                    best_loss=f"{self._best_loss:.4f}",
                )
                control.should_training_stop = True


def build_callbacks(config: "ForgeConfig") -> list[TrainerCallback]:
    """Build callback list from config."""
    callbacks: list[TrainerCallback] = [ForgeProgressCallback()]

    # Add early stopping by default
    callbacks.append(EarlyStoppingCallback(patience=3))

    return callbacks
