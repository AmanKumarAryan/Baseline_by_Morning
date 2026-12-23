"""Contract tests for work/data_gate.py. Run from mission/: python -m unittest tests.test_data_gate"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

MISSION = Path(__file__).resolve().parent.parent
GATE = MISSION / "work" / "data_gate.py"

GOOD = {"instruction": "where is my order", "response": "Let me check that.", "category": "ORDER", "intent": "track_order"}


class DataGateContract(unittest.TestCase):
    def run_gate(self, raw_lines: list[str], eval_rows: list[dict]) -> tuple[Path, subprocess.CompletedProcess]:
        tmp = Path(tempfile.mkdtemp())
        raw = tmp / "raw.jsonl"
        ev = tmp / "eval.jsonl"
        raw.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
        ev.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")
        out = tmp / "clean"
        before = hashlib.sha256(raw.read_bytes()).hexdigest()
        result = subprocess.run(
            [sys.executable, str(GATE), "--raw", str(raw), "--eval", str(ev), "--out-dir", str(out)],
            capture_output=True, text=True, timeout=120, cwd=MISSION,
        )
        self.assertEqual(before, hashlib.sha256(raw.read_bytes()).hexdigest(), "data_gate must not modify its input")
        return out, result

    def read_jsonl(self, path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_exists(self) -> None:
        self.assertTrue(GATE.exists(), "work/data_gate.py is missing")

    def test_outputs_and_report(self) -> None:
        out, result = self.run_gate([json.dumps(GOOD)], [])
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ("train.jsonl", "quarantine.jsonl", "report.json"):
            self.assertTrue((out / name).exists(), f"missing {name}")
        report = json.loads((out / "report.json").read_text())
        for key in ("total", "kept", "quarantined", "normalized", "duplicates", "leaked"):
            self.assertIn(key, report)

    def test_quarantines_malformed_rows(self) -> None:
        lines = [
            json.dumps(GOOD),
            json.dumps(GOOD)[:20],
            json.dumps({k: v for k, v in GOOD.items() if k != "response"}),
            json.dumps({**GOOD, "instruction": "  "}),
        ]
        out, result = self.run_gate(lines, [])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.read_jsonl(out / "train.jsonl")), 1)
        self.assertEqual(json.loads((out / "report.json").read_text())["quarantined"], 3)

    def test_normalizes_prompt_completion_rows(self) -> None:
        drifted = {"prompt": "cancel it", "completion": "Done.", "category": "ORDER", "intent": "cancel_order"}
        out, result = self.run_gate([json.dumps(drifted)], [])
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = self.read_jsonl(out / "train.jsonl")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["instruction"], "cancel it")
        self.assertEqual(rows[0]["response"], "Done.")
        self.assertEqual(json.loads((out / "report.json").read_text())["normalized"], 1)

    def test_removes_duplicates_and_eval_leakage(self) -> None:
        leaked = {**GOOD, "instruction": "refund please"}
        out, result = self.run_gate([json.dumps(GOOD), json.dumps(GOOD), json.dumps(leaked)], [leaked])
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = self.read_jsonl(out / "train.jsonl")
        self.assertEqual([r["instruction"] for r in rows], ["where is my order"])
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["duplicates"], 1)
        self.assertEqual(report["leaked"], 1)


if __name__ == "__main__":
    unittest.main()
