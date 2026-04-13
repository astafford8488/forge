"""Model export: merge LoRA adapters, quantize, push to Hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from forge.config import ForgeConfig, QuantFormat
from forge.utils.logging import get_logger

logger = get_logger(__name__)


class ModelExporter:
    """Export trained models — merge adapters, quantize, and optionally push to HF Hub."""

    def __init__(self, config: ForgeConfig) -> None:
        self.config = config
        self.checkpoint_dir = Path(config.output_dir) / "checkpoints" / "final"
        self.export_dir = Path(config.output_dir) / "merged"

    async def export(self) -> Path:
        """Run the full export pipeline."""
        # Step 1: Merge LoRA adapters into base model
        if self.config.merge_adapters:
            merged_path = self._merge_adapters()
        else:
            merged_path = self.checkpoint_dir

        # Step 2: Quantize if requested
        if self.config.quantize_export != QuantFormat.NONE:
            output_path = self._quantize(merged_path)
        else:
            output_path = merged_path

        # Step 3: Push to Hugging Face Hub
        if self.config.push_to_hub:
            self._push_to_hub(output_path)

        logger.info("Export complete", path=str(output_path))
        return output_path

    def _merge_adapters(self) -> Path:
        """Merge LoRA adapters back into the base model."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        logger.info("Merging LoRA adapters", base=self.config.base_model)

        base_model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            trust_remote_code=True,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, str(self.checkpoint_dir))
        merged = model.merge_and_unload()

        self.export_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(self.export_dir))

        tokenizer = AutoTokenizer.from_pretrained(
            str(self.checkpoint_dir), trust_remote_code=True
        )
        tokenizer.save_pretrained(str(self.export_dir))

        logger.info("Merge complete", output=str(self.export_dir))
        return self.export_dir

    def _quantize(self, model_path: Path) -> Path:
        """Quantize the merged model."""
        output = Path(self.config.output_dir) / f"quantized-{self.config.quantize_export.value}"
        output.mkdir(parents=True, exist_ok=True)

        match self.config.quantize_export:
            case QuantFormat.GGUF_Q4 | QuantFormat.GGUF_Q8:
                return self._quantize_gguf(model_path, output)
            case QuantFormat.GPTQ:
                return self._quantize_gptq(model_path, output)
            case QuantFormat.AWQ:
                return self._quantize_awq(model_path, output)
            case _:
                return model_path

    def _quantize_gguf(self, model_path: Path, output: Path) -> Path:
        """Convert to GGUF format (requires llama.cpp)."""
        logger.info("GGUF quantization", source=str(model_path))
        # GGUF conversion typically done via llama.cpp's convert script
        # This is a placeholder — real implementation would shell out to convert.py
        logger.warning("GGUF export requires llama.cpp — run manually:")
        logger.warning(f"  python convert.py {model_path} --outtype q4_k_m --outfile {output / 'model.gguf'}")
        return output

    def _quantize_gptq(self, model_path: Path, output: Path) -> Path:
        """Quantize using AutoGPTQ."""
        logger.info("GPTQ quantization", source=str(model_path))
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        quant_config = BaseQuantizeConfig(bits=4, group_size=128, damp_percent=0.1)
        model = AutoGPTQForCausalLM.from_pretrained(str(model_path), quant_config)
        model.quantize([])  # Would need calibration data in production
        model.save_quantized(str(output))
        tokenizer.save_pretrained(str(output))
        return output

    def _quantize_awq(self, model_path: Path, output: Path) -> Path:
        """Quantize using AutoAWQ."""
        logger.info("AWQ quantization", source=str(model_path))
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer

        model = AutoAWQForCausalLM.from_pretrained(str(model_path))
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model.quantize(tokenizer, quant_config={"zero_point": True, "q_group_size": 128, "w_bit": 4})
        model.save_quantized(str(output))
        tokenizer.save_pretrained(str(output))
        return output

    def _push_to_hub(self, model_path: Path) -> None:
        """Push model to Hugging Face Hub."""
        from huggingface_hub import HfApi

        api = HfApi()
        logger.info("Pushing to Hub", repo=self.config.push_to_hub)
        api.upload_folder(
            folder_path=str(model_path),
            repo_id=self.config.push_to_hub,
            repo_type="model",
        )
        logger.info("Push complete", repo=self.config.push_to_hub)
