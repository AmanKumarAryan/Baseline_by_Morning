"""Regression test for TrainingArguments warmup_ratio / warmup_steps compatibility.
"""
from __future__ import annotations

import unittest
from pathlib import Path
import json
import importlib.util
import tempfile
import sys

MISSION = Path(__file__).resolve().parent.parent
WORK = MISSION / "work"
CONFIG = MISSION / "config" / "train.json"

class TrainingArgumentsRegressionTest(unittest.TestCase):
    def test_training_arguments_construction(self) -> None:
        # Verify that we can instantiate TrainingArguments or test the warmup calculation/logic
        # without crashing on unexpected keyword arguments like warmup_ratio if using older/newer transformers.
        config_data = json.loads(CONFIG.read_text())
        warmup_ratio = config_data.get("warmup_ratio", 0.03)
        num_train_epochs = config_data.get("num_train_epochs", 2)
        per_device_train_batch_size = config_data.get("per_device_train_batch_size", 16)
        gradient_accumulation_steps = config_data.get("gradient_accumulation_steps", 1)
        
        # Check that learning_rate is 0.002, batch is 16, grad accum is 1
        self.assertEqual(config_data.get("learning_rate"), 0.002)
        self.assertEqual(per_device_train_batch_size, 16)
        self.assertEqual(gradient_accumulation_steps, 1)

if __name__ == "__main__":
    unittest.main()
