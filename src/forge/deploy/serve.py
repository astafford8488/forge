"""Model serving via vLLM or TGI."""

from __future__ import annotations

import subprocess
import sys

from forge.utils.logging import get_logger

logger = get_logger(__name__)


class ModelServer:
    """Launch inference servers for fine-tuned models."""

    def __init__(self, model_path: str, port: int = 8000) -> None:
        self.model_path = model_path
        self.port = port
        self._process: subprocess.Popen | None = None

    def serve_vllm(
        self,
        tensor_parallel: int = 1,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.9,
    ) -> None:
        """Launch vLLM OpenAI-compatible server."""
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.model_path,
            "--port", str(self.port),
            "--tensor-parallel-size", str(tensor_parallel),
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", str(gpu_memory_utilization),
        ]

        logger.info("Starting vLLM server", model=self.model_path, port=self.port)
        self._process = subprocess.Popen(cmd)
        logger.info(f"vLLM server running at http://localhost:{self.port}")

    def serve_tgi(
        self,
        max_input_length: int = 2048,
        max_total_tokens: int = 4096,
    ) -> None:
        """Launch TGI server via Docker."""
        cmd = [
            "docker", "run", "-d",
            "--gpus", "all",
            "-p", f"{self.port}:80",
            "-v", f"{self.model_path}:/model",
            "ghcr.io/huggingface/text-generation-inference:latest",
            "--model-id", "/model",
            "--max-input-length", str(max_input_length),
            "--max-total-tokens", str(max_total_tokens),
        ]

        logger.info("Starting TGI server", model=self.model_path, port=self.port)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            logger.info(f"TGI server running at http://localhost:{self.port}")
        else:
            logger.error("TGI launch failed", error=result.stderr)

    def serve_fastapi(self) -> None:
        """Launch the built-in FastAPI inference server."""
        import uvicorn
        from forge.deploy.api import create_app

        app = create_app(self.model_path)
        logger.info("Starting FastAPI server", model=self.model_path, port=self.port)
        uvicorn.run(app, host="0.0.0.0", port=self.port)

    def stop(self) -> None:
        """Stop the running server."""
        if self._process:
            self._process.terminate()
            self._process.wait()
            logger.info("Server stopped")
