"""Shared checkpoint helpers used by the training team."""
from __future__ import annotations

import os

CHECKPOINT_PREFIX = "checkpoint-"


def list_checkpoints(run_dir: str) -> list[str]:
    """Return checkpoint directory names in run_dir."""
    if not os.path.isdir(run_dir):
        return []
    return [
        name
        for name in os.listdir(run_dir)
        if name.startswith(CHECKPOINT_PREFIX) and os.path.isdir(os.path.join(run_dir, name))
    ]


def latest_checkpoint(run_dir: str) -> str | None:
    """Return the path of the most recent checkpoint in run_dir, or None."""
    names = list_checkpoints(run_dir)
    if not names:
        return None
    return os.path.join(run_dir, sorted(names)[-1])


def checkpoint_step(path: str) -> int:
    """Return the global step encoded in a checkpoint directory name."""
    return int(os.path.basename(path.rstrip("/"))[len(CHECKPOINT_PREFIX):])
