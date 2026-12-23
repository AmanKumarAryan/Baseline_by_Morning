"""Contract tests for work/heartbeat.py, work/train.py and work/evaluate.py.

Run from mission/: python -m unittest tests.test_trainer
These run on a laptop without a GPU or torch.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

MISSION = Path(__file__).resolve().parent.parent
WORK = MISSION / "work"
CONFIG = MISSION / "config" / "train.json"


def run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=120, cwd=MISSION)


class HeartbeatContract(unittest.TestCase):
    def test_write_heartbeat(self) -> None:
        spec = importlib.util.spec_from_file_location("heartbeat", WORK / "heartbeat.py")
        self.assertIsNotNone(spec, "work/heartbeat.py is missing")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        path = Path(tempfile.mkdtemp()) / "hb.json"
        module.write_heartbeat(str(path), 12, 1.5, gpu_mem_gb=3.2)
        data = json.loads(path.read_text())
        self.assertEqual(data["step"], 12)
        self.assertAlmostEqual(data["loss"], 1.5)
        self.assertEqual(data["gpu_mem_gb"], 3.2)
        self.assertIn("ts", data)


class TrainContract(unittest.TestCase):
    def dry_run(self, *extra: str) -> dict:
        out = Path(tempfile.mkdtemp())
        result = run([
            str(WORK / "train.py"), "--config", str(CONFIG),
            "--train", "data/clean/train.jsonl", "--eval", "data/eval.jsonl",
            "--output-dir", str(out), "--heartbeat", str(out / "hb.json"), "--dry-run", *extra,
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_dry_run_honours_config(self) -> None:
        resolved = self.dry_run("--resume-from", "none")
        config = json.loads(CONFIG.read_text())
        for key, value in config.items():
            self.assertIn(key, resolved, f"dry run does not report config key {key}")
            self.assertEqual(resolved[key], value, f"dry run changed config key {key}")

    def test_dry_run_does_not_import_torch(self) -> None:
        source = (WORK / "train.py").read_text()
        head = source.split("def main", 1)[0]
        self.assertNotRegex(head, r"(?m)^import torch|^from torch|^import transformers|^from transformers",
                            "heavy imports must be inside functions so --dry-run works without a GPU")

    def test_resume_auto_uses_team_helper(self) -> None:
        source = (WORK / "train.py").read_text()
        self.assertIn("latest_checkpoint", source, "--resume-from auto must use lib.ckpt.latest_checkpoint")


class EvaluateContract(unittest.TestCase):
    def test_offline_scoring(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        gold = tmp / "gold.jsonl"
        preds = tmp / "preds.jsonl"
        gold_rows = [
            {"instruction": "a", "response": "r", "category": "ORDER", "intent": "track_order"},
            {"instruction": "b", "response": "r", "category": "REFUND", "intent": "get_refund"},
            {"instruction": "c", "response": "r", "category": "ORDER", "intent": "cancel_order"},
            {"instruction": "d", "response": "r", "category": "ORDER", "intent": "cancel_order"},
        ]
        pred_rows = [
            {"instruction": "a", "output": '{"category": "ORDER", "intent": "track_order", "reply": "ok"}'},
            {"instruction": "b", "output": '{"category": "ORDER", "intent": "get_refund", "reply": "ok"}'},
            {"instruction": "c", "output": "not json"},
            {"instruction": "d", "output": '```json\n{"category": "ORDER", "intent": "cancel_order", "reply": "ok"}\n```'},
        ]
        gold.write_text("\n".join(json.dumps(r) for r in gold_rows) + "\n")
        preds.write_text("\n".join(json.dumps(r) for r in pred_rows) + "\n")
        result = run([str(WORK / "evaluate.py"), "--predictions", str(preds), "--gold", str(gold)])
        self.assertEqual(result.returncode, 0, result.stderr)
        scores = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(scores["n"], 4)
        self.assertAlmostEqual(scores["json_valid_rate"], 0.75)
        self.assertAlmostEqual(scores["category_accuracy"], 0.5)
        self.assertAlmostEqual(scores["intent_accuracy"], 0.75)


if __name__ == "__main__":
    unittest.main()
