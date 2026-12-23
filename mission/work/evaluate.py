#!/usr/bin/env python3
"""
work/evaluate.py: Offline scoring and GPU evaluation script.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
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
        Path("/tmp").resolve(),
    ]
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Path outside allowed directories (mission folder or /content): {p}")
    return resolved


def evaluate_predictions(pred_rows: list[dict], gold_rows: list[dict]) -> dict:
    """Score predictions against gold eval rows."""
    n = len(gold_rows)
    if n == 0:
        return {
            "json_valid_rate": 0.0,
            "category_accuracy": 0.0,
            "intent_accuracy": 0.0,
            "n": 0
        }

    gold_map = {}
    for g in gold_rows:
        instr = g.get("instruction", "").strip()
        gold_map[instr] = g

    valid_json_count = 0
    category_correct_count = 0
    intent_correct_count = 0

    for p in pred_rows:
        instr = p.get("instruction", "").strip()
        output_text = p.get("output", "")
        
        gold = gold_map.get(instr)
        if not gold:
            continue

        cleaned_text = output_text.strip()
        if cleaned_text.startswith("```"):
            cleaned_text = re.sub(r"^```(?:json)?\s*\n?", "", cleaned_text, flags=re.IGNORECASE)
            cleaned_text = re.sub(r"\n?```\s*$", "", cleaned_text)
            cleaned_text = cleaned_text.strip()

        parsed = None
        try:
            parsed = json.loads(cleaned_text)
            if isinstance(parsed, dict):
                valid_json_count += 1
        except Exception:
            m = re.search(r"\{.*\}", cleaned_text, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        valid_json_count += 1
                except Exception:
                    pass

        if isinstance(parsed, dict):
            pred_cat = str(parsed.get("category", "")).strip()
            pred_intent = str(parsed.get("intent", "")).strip()
            gold_cat = str(gold.get("category", "")).strip()
            gold_intent = str(gold.get("intent", "")).strip()

            if pred_cat and pred_cat == gold_cat:
                category_correct_count += 1
            if pred_intent and pred_intent == gold_intent:
                intent_correct_count += 1

    json_valid_rate = valid_json_count / n
    category_accuracy = category_correct_count / n
    intent_accuracy = intent_correct_count / n

    return {
        "json_valid_rate": json_valid_rate,
        "category_accuracy": category_accuracy,
        "intent_accuracy": intent_accuracy,
        "n": n
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate support-ticket triage predictions.")
    parser.add_argument("--predictions", type=Path, help="Path to predictions jsonl")
    parser.add_argument("--gold", type=Path, required=True, help="Path to gold eval jsonl")
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument("--config", type=Path, help="Path to train config json")
    parser.add_argument("--out", type=Path, help="Output path for generated predictions jsonl")
    args = parser.parse_args()

    if args.predictions:
        args.predictions = validate_path(args.predictions)
    if args.gold:
        args.gold = validate_path(args.gold)
    if args.checkpoint:
        validate_path(args.checkpoint)
    if args.config:
        args.config = validate_path(args.config)
    if args.out:
        args.out = validate_path(args.out)

    gold_path: Path = args.gold
    gold_rows = []
    if gold_path.exists():
        for line in gold_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    gold_rows.append(json.loads(line))
                except Exception:
                    pass

    if args.predictions:
        pred_path: Path = args.predictions
        pred_rows = []
        if pred_path.exists():
            for line in pred_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        pred_rows.append(json.loads(line))
                    except Exception:
                        pass
        scores = evaluate_predictions(pred_rows, gold_rows)
        print(json.dumps(scores))
    elif args.checkpoint:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        config_path = args.config
        config = {}
        if config_path and config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))

        base_model_name = config.get("base_model", "Qwen/Qwen3-4B-Instruct-2507")
        print(f"Loading base model {base_model_name} in 4-bit with adapter from {args.checkpoint}...", file=sys.stderr)

        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )

        tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        model = PeftModel.from_pretrained(model, args.checkpoint)
        model.eval()

        pred_rows = []
        out_rows = []

        for row in gold_rows:
            instruction = row.get("instruction", "")
            messages = [
                {"role": "user", "content": instruction}
            ]
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.pad_token_id
                )
            
            gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            output_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

            pred_row = {
                "instruction": instruction,
                "output": output_text
            }
            pred_rows.append(pred_row)
            out_rows.append(pred_row)

        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")

        scores = evaluate_predictions(pred_rows, gold_rows)
        print(json.dumps(scores, indent=2))
    else:
        print("Error: specify either --predictions or --checkpoint", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
