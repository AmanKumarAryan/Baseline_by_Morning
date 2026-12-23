#!/usr/bin/env python3
"""
work/heartbeat.py: Atomic heartbeat writer.
"""
from __future__ import annotations

import json
import os
import tempfile
import time


def write_heartbeat(path: str, step: int, loss: float, **extra) -> None:
    """Write one JSON object atomically to path, with ts, step, loss, and extras."""
    data = {
        "ts": time.time(),
        "step": step,
        "loss": loss,
        **extra,
    }
    dir_name = os.path.dirname(os.path.abspath(path))
    os.makedirs(dir_name, exist_ok=True)
    
    # Atomic write via temporary file in the same directory
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, prefix=".hb_tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        raise
