"""Example: Fine-tune a model for code generation."""

import asyncio

from forge import ForgeConfig, Pipeline
from forge.config import DataFormat


async def main() -> None:
    config = ForgeConfig(
        base_model="codellama/CodeLlama-7b-Instruct-hf",
        dataset="iamtarun/python_code_instructions_18k_alpaca",
        output_dir="./output/codegen-7b",
        method="qlora",
        format=DataFormat.ALPACA,
        lora={"rank": 64, "alpha": 128, "dropout": 0.05},
        training={
            "epochs": 2,
            "batch_size": 4,
            "gradient_accumulation": 8,
            "learning_rate": 1e-4,
            "max_seq_length": 2048,
        },
    )

    pipeline = Pipeline(config)
    result = await pipeline.run()

    print(f"\nModel saved to: {result.model_path}")
    print(f"Eval scores: {result.eval_scores}")
    print(f"Training time: {result.duration_seconds:.0f}s")


if __name__ == "__main__":
    asyncio.run(main())
