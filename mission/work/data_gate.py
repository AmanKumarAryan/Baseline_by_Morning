#!/usr/bin/env python3
"""
work/data_gate.py: Data auditing, cleaning, and preparation script for fine-tuning.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

def main() -> None:
    parser = argparse.ArgumentParser(description="Data Gate cleaning and auditing script.")
    parser.add_argument("--raw", required=True, type=Path, help="Path to raw training jsonl")
    parser.add_argument("--eval", required=True, type=Path, help="Path to eval jsonl")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for clean data")
    args = parser.parse_args()

    raw_path: Path = args.raw
    eval_path: Path = args.eval
    out_dir: Path = args.out_dir

    out_dir.mkdir(parents=True, exist_ok=True)

    # Load allowed categories and intents if labels.json exists, or load valid ones.
    # Let's load categories and intents from data/labels.json relative to repo root if possible.
    repo_root = Path(__file__).resolve().parent.parent
    labels_path = repo_root / "data" / "labels.json"
    valid_categories = set()
    valid_intents = set()
    if labels_path.exists():
        try:
            labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
            valid_categories = set(labels_data.get("categories", []))
            valid_intents = set(labels_data.get("intents", []))
        except Exception:
            pass

    # Load eval instructions for leak detection
    eval_instructions = set()
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                instr = row.get("instruction") or row.get("prompt")
                if instr:
                    eval_instructions.add(str(instr).strip())
            except Exception:
                pass

    total = 0
    kept = 0
    quarantined = 0
    normalized = 0
    duplicates = 0
    leaked = 0

    seen_pairs = set() # set of (instruction, response)
    seen_instructions = set() # to track exact duplicate instruction/response or instruction uniqueness if needed

    train_rows = []
    quarantine_rows = []

    if raw_path.exists():
        for raw_line in raw_path.read_text(encoding="utf-8").splitlines():
            raw_line_str = raw_line
            # check if line is empty/whitespace
            if not raw_line_str.strip():
                continue
            total += 1

            # 1. Parse JSON
            try:
                row = json.loads(raw_line_str)
            except Exception as e:
                quarantine_rows.append({
                    "raw": raw_line_str,
                    "reason": f"invalid json: {e}"
                })
                quarantined += 1
                continue

            if not isinstance(row, dict):
                quarantine_rows.append({
                    "raw": raw_line_str,
                    "reason": "row is not a json object"
                })
                quarantined += 1
                continue

            is_normalized = False

            # 2. Handle prompt/completion -> instruction/response normalization
            if "instruction" not in row or not row.get("instruction"):
                if "prompt" in row and row.get("prompt"):
                    row["instruction"] = row["prompt"]
                    is_normalized = True

            if "response" not in row or not row.get("response"):
                if "completion" in row and row.get("completion"):
                    row["response"] = row["completion"]
                    is_normalized = True

            # 3. Check required fields: instruction, response, category, intent
            instruction = row.get("instruction")
            response = row.get("response")
            category = row.get("category")
            intent = row.get("intent")

            missing_reasons = []
            if instruction is None or (isinstance(instruction, str) and not instruction.strip()):
                missing_reasons.append("missing or blank instruction")
            if response is None or (isinstance(response, str) and not response.strip()):
                missing_reasons.append("missing or blank response")
            if category is None or (isinstance(category, str) and not category.strip()):
                missing_reasons.append("missing category")
            if intent is None or (isinstance(intent, str) and not intent.strip()):
                missing_reasons.append("missing intent")

            if valid_categories and category not in valid_categories:
                # Should we quarantine invalid category/intent? The contract test checks:
                # quarantine rows with a missing or blank instruction or response, a missing category or intent, or invalid JSON, with the reason;
                pass

            if missing_reasons:
                quarantine_rows.append({
                    "row": row,
                    "reason": ", ".join(missing_reasons)
                })
                quarantined += 1
                continue

            instr_str = str(instruction).strip()
            resp_str = str(response).strip()

            # 4. Check eval leakage (instruction appears in eval)
            if instr_str in eval_instructions:
                quarantine_rows.append({
                    "row": row,
                    "reason": "eval leakage: instruction appears in eval"
                })
                leaked += 1
                quarantined += 1
                continue

            # 5. Check exact duplicate rows (same instruction and response)
            pair_key = (instr_str, resp_str)
            if pair_key in seen_pairs:
                quarantine_rows.append({
                    "row": row,
                    "reason": "duplicate row"
                })
                duplicates += 1
                quarantined += 1
                continue

            seen_pairs.add(pair_key)
            if is_normalized:
                normalized += 1

            cleaned_row = {
                "instruction": instr_str,
                "response": resp_str,
                "category": str(category).strip(),
                "intent": str(intent).strip()
            }
            train_rows.append(cleaned_row)
            kept += 1

    # Calculate longest kept row in characters
    longest_chars = 0
    for r in train_rows:
        length = len(json.dumps(r, ensure_ascii=False))
        if length > longest_chars:
            longest_chars = length

    # Write outputs
    train_file = out_dir / "train.jsonl"
    quarantine_file = out_dir / "quarantine.jsonl"
    report_file = out_dir / "report.json"

    train_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + ("\n" if train_rows else ""), encoding="utf-8")
    quarantine_file.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in quarantine_rows) + ("\n" if quarantine_rows else ""), encoding="utf-8")

    report = {
        "total": total,
        "kept": kept,
        "quarantined": quarantined,
        "normalized": normalized,
        "duplicates": duplicates,
        "leaked": leaked,
        "longest_kept_chars": longest_chars
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
