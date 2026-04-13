"""FastAPI inference endpoint for fine-tuned models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    stop: list[str] | None = None


class GenerateResponse(BaseModel):
    text: str
    tokens_generated: int
    model: str


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str


def create_app(model_path: str) -> Any:
    """Create a FastAPI inference app for the given model."""
    from fastapi import FastAPI

    app = FastAPI(title="FORGE Inference API", version="0.1.0")

    # Lazy-loaded model state
    state: dict[str, Any] = {}

    @app.on_event("startup")
    async def load_model() -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        state["tokenizer"] = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        state["model"] = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, device_map="auto"
        )
        state["device"] = str(state["model"].device)
        state["model_path"] = model_path

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="healthy",
            model=state.get("model_path", "loading..."),
            device=state.get("device", "unknown"),
        )

    @app.post("/generate", response_model=GenerateResponse)
    async def generate(request: GenerateRequest) -> GenerateResponse:
        import torch

        tokenizer = state["tokenizer"]
        model = state["model"]

        inputs = tokenizer(request.prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature if request.temperature > 0 else None,
                top_p=request.top_p,
                do_sample=request.temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated_ids = outputs[0][input_len:]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        return GenerateResponse(
            text=text,
            tokens_generated=len(generated_ids),
            model=state["model_path"],
        )

    return app
