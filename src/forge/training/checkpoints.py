"""Checkpoint management: listing, loading, and cleanup."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from forge.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Checkpoint:
    path: Path
    step: int
    size_mb: float

    @property
    def name(self) -> str:
        return self.path.name


class CheckpointManager:
    """Manage training checkpoints — list, prune, and load."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def list_checkpoints(self) -> list[Checkpoint]:
        """List all checkpoints sorted by step number."""
        checkpoints = []
        for d in self.output_dir.iterdir():
            if d.is_dir() and d.name.startswith("checkpoint-"):
                try:
                    step = int(d.name.split("-")[1])
                except (IndexError, ValueError):
                    continue

                size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                checkpoints.append(
                    Checkpoint(path=d, step=step, size_mb=size / (1024 * 1024))
                )

        return sorted(checkpoints, key=lambda c: c.step)

    def get_latest(self) -> Checkpoint | None:
        """Get the most recent checkpoint."""
        checkpoints = self.list_checkpoints()
        return checkpoints[-1] if checkpoints else None

    def get_best(self) -> Path | None:
        """Get the 'final' (best) checkpoint if it exists."""
        final = self.output_dir / "final"
        return final if final.exists() else None

    def prune(self, keep: int = 3) -> int:
        """Remove old checkpoints, keeping the N most recent."""
        checkpoints = self.list_checkpoints()
        if len(checkpoints) <= keep:
            return 0

        to_remove = checkpoints[:-keep]
        for cp in to_remove:
            shutil.rmtree(cp.path)
            logger.info("Removed checkpoint", name=cp.name, size_mb=f"{cp.size_mb:.1f}")

        return len(to_remove)

    def total_size_mb(self) -> float:
        """Total disk usage of all checkpoints."""
        return sum(cp.size_mb for cp in self.list_checkpoints())
