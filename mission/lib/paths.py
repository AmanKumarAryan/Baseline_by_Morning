from __future__ import annotations

import tempfile
from pathlib import Path


def validate_path(p: Path | str | None) -> Path | None:
    if p is None:
        return None
    resolved = Path(p).resolve()
    allowed_roots = [
        Path(__file__).resolve().parent.parent,
        Path("/content").resolve(),
        Path(tempfile.gettempdir()).resolve(),
    ]
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Path outside allowed directories (mission folder or /content): {p}")
    return resolved
