"""Example: Fine-tune for medical Q&A with domain-specific processing."""

import asyncio

from forge import ForgeConfig, Pipeline
from forge.data import DataProcessor, DataFormatter


async def main() -> None:
    # Step 1: Custom data processing for medical domain
    processor = DataProcessor(
        dedup=True,
        min_length=50,
        max_length=4096,
        quality_threshold=0.8,  # Higher threshold for medical data
        remove_pii=True,        # Critical for medical data
    )

    config = ForgeConfig(
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        dataset="medalpaca/medical_meadow_medical_flashcards",
        output_dir="./output/medical-llama-8b",
        method="qlora",
        format="chatml",
        training={
            "epochs": 3,
            "batch_size": 2,
            "gradient_accumulation": 16,
            "learning_rate": 5e-5,  # Lower LR for domain adaptation
            "max_seq_length": 2048,
            "warmup_ratio": 0.1,    # More warmup for stability
        },
        lora={
            "rank": 128,   # Higher rank for domain knowledge
            "alpha": 256,
        },
    )

    pipeline = Pipeline(config)
    result = await pipeline.run()

    print(f"\nMedical model saved to: {result.model_path}")
    print(f"Data stats: {result.data_stats}")
    print(f"Eval scores: {result.eval_scores}")


if __name__ == "__main__":
    asyncio.run(main())
