"""LoRA and QLoRA training via PEFT + Transformers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from forge.config import ForgeConfig, TrainingMethod
from forge.training.callbacks import build_callbacks
from forge.utils.logging import get_logger

logger = get_logger(__name__)


class LoRATrainer:
    """Configurable LoRA/QLoRA trainer wrapping HuggingFace PEFT + Transformers."""

    def __init__(self, config: ForgeConfig) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir) / "checkpoints"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def train(self, data: list[dict[str, str]]) -> dict[str, Any]:
        """Run the training loop. Returns training stats."""
        from datasets import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            TrainingArguments,
            BitsAndBytesConfig,
        )
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from trl import SFTTrainer

        logger.info(
            "Starting training",
            model=self.config.base_model,
            method=self.config.method.value,
            samples=len(data),
        )

        tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Load model with quantization for QLoRA
        model_kwargs: dict[str, Any] = {"trust_remote_code": True}

        if self.config.method == TrainingMethod.QLORA:
            import torch

            compute_dtype = getattr(torch, self.config.quantization.compute_dtype)
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=self.config.quantization.bits == 4,
                load_in_8bit=self.config.quantization.bits == 8,
                bnb_4bit_quant_type=self.config.quantization.quant_type,
                bnb_4bit_use_double_quant=self.config.quantization.double_quant,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            model_kwargs["torch_dtype"] = compute_dtype

        model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model, **model_kwargs
        )

        if self.config.method == TrainingMethod.QLORA:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=self.config.training.gradient_checkpointing
            )

        # LoRA config
        lora_config = LoraConfig(
            r=self.config.lora.rank,
            lora_alpha=self.config.lora.alpha,
            lora_dropout=self.config.lora.dropout,
            target_modules=self.config.lora.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )

        model = get_peft_model(model, lora_config)
        trainable, total = model.get_nb_trainable_parameters()
        logger.info(
            "Model loaded",
            trainable_params=f"{trainable:,}",
            total_params=f"{total:,}",
            trainable_pct=f"{trainable / total * 100:.2f}%",
        )

        # Prepare dataset
        dataset = Dataset.from_list(data)
        split = dataset.train_test_split(
            test_size=self.config.test_split, seed=self.config.seed
        )

        # Training arguments
        tp = self.config.training
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=tp.epochs,
            per_device_train_batch_size=tp.batch_size,
            gradient_accumulation_steps=tp.gradient_accumulation,
            learning_rate=tp.learning_rate,
            lr_scheduler_type=tp.scheduler,
            warmup_ratio=tp.warmup_ratio,
            weight_decay=tp.weight_decay,
            max_grad_norm=tp.max_grad_norm,
            bf16=tp.mixed_precision == "bf16",
            fp16=tp.mixed_precision == "fp16",
            gradient_checkpointing=tp.gradient_checkpointing,
            logging_steps=self.config.logging.log_steps,
            save_steps=self.config.logging.save_steps,
            eval_steps=self.config.logging.eval_steps,
            eval_strategy="steps",
            save_total_limit=3,
            load_best_model_at_end=True,
            report_to="wandb" if self.config.logging.wandb_project else "none",
            run_name=self.config.logging.wandb_project,
            seed=self.config.seed,
        )

        # Callbacks
        callbacks = build_callbacks(self.config)

        # Train
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=split["train"],
            eval_dataset=split["test"],
            tokenizer=tokenizer,
            callbacks=callbacks,
            max_seq_length=tp.max_seq_length,
        )

        train_result = trainer.train()

        # Save final checkpoint
        final_dir = self.output_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

        metrics = train_result.metrics
        metrics["trainable_params"] = trainable
        metrics["total_params"] = total

        logger.info("Training complete", **{k: str(v) for k, v in metrics.items()})

        return metrics
