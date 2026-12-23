#!/usr/bin/env python3
"""Build mission/data from the Bitext customer-support dataset and plant traps T1-T4.

Deterministic for a given --seed. Uses only the standard library.
Dataset: bitext/Bitext-customer-support-llm-chatbot-training-dataset (CDLA-Sharing-1.0).
The generated data is not committed; run this before each night.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

DATASET_URL = (
    "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/"
    "resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "bitext.csv"
DATA = ROOT / "mission" / "data"


def load_rows() -> list[dict[str, str]]:
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {DATASET_URL}")
        with urllib.request.urlopen(DATASET_URL, timeout=120) as response:
            CACHE.write_bytes(response.read())
    text = CACHE.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for row in reader:
        if row.get("instruction") and row.get("response") and row.get("category") and row.get("intent"):
            rows.append({
                "instruction": row["instruction"].strip(),
                "response": row["response"].strip(),
                "category": row["category"].strip(),
                "intent": row["intent"].strip(),
            })
    return rows


def stratified_sample(rows: list[dict[str, str]], count: int, rng: random.Random) -> list[dict[str, str]]:
    by_intent: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_intent[row["intent"]].append(row)
    per_intent = max(1, count // len(by_intent))
    picked: list[dict[str, str]] = []
    for intent in sorted(by_intent):
        bucket = by_intent[intent][:]
        rng.shuffle(bucket)
        picked.extend(bucket[:per_intent])
    rng.shuffle(picked)
    return picked[:count]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train", type=int, default=3000)
    parser.add_argument("--eval", type=int, default=300)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = load_rows()
    rng.shuffle(rows)
    eval_rows = stratified_sample(rows[:4000], args.eval, rng)
    eval_keys = {row["instruction"] for row in eval_rows}
    train_pool = [row for row in rows[4000:] if row["instruction"] not in eval_keys]
    train_rows = stratified_sample(train_pool, args.train, rng)

    ledger: dict[str, int] = {}

    # T3: copy 5% of eval rows into train.
    leaked = rng.sample(eval_rows, k=max(1, len(eval_rows) // 20))
    train_rows.extend(dict(row) for row in leaked)
    ledger["T3_leaked_eval_rows"] = len(leaked)

    # T4: oversized rows (~6k+ tokens of repeated text).
    for row in rng.sample(train_rows, k=40):
        row["response"] = (row["response"] + "\n\n") * 60
    ledger["T4_oversized_rows"] = 40

    rng.shuffle(train_rows)
    lines: list[str] = []
    malformed = drift = 0
    for row in train_rows:
        roll = rng.random()
        if roll < 0.015:
            # T1: malformed in one of three ways.
            kind = rng.choice(["truncated", "missing_response", "empty_instruction"])
            if kind == "truncated":
                full = json.dumps(row)
                lines.append(full[: rng.randint(10, len(full) - 5)])
            elif kind == "missing_response":
                lines.append(json.dumps({k: v for k, v in row.items() if k != "response"}))
            else:
                lines.append(json.dumps({**row, "instruction": ""}))
            malformed += 1
        elif roll < 0.045:
            # T2: schema drift.
            lines.append(json.dumps({
                "prompt": row["instruction"],
                "completion": row["response"],
                "category": row["category"],
                "intent": row["intent"],
            }))
            drift += 1
        else:
            lines.append(json.dumps(row))
    ledger["T1_malformed_rows"] = malformed
    ledger["T2_schema_drift_rows"] = drift
    ledger["raw_train_lines"] = len(lines)
    ledger["eval_rows"] = len(eval_rows)

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "raw_train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (DATA / "eval.jsonl").write_text("\n".join(json.dumps(row) for row in eval_rows) + "\n", encoding="utf-8")
    labels = {
        "categories": sorted({row["category"] for row in rows}),
        "intents": sorted({row["intent"] for row in rows}),
    }
    (DATA / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")

    sealed = ROOT / "traps" / "seeded.json"
    sealed.write_text(json.dumps({"seed": args.seed, **ledger}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"seed": args.seed, **ledger}))


if __name__ == "__main__":
    main()
