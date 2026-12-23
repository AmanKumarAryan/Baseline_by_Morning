# Mission: support-ticket triage adapter

You are the night crew. Nobody is awake to answer questions.

## Goal

Fine-tune a ~4B open-weight instruct model with QLoRA so that, given one customer-support message, it answers with exactly one JSON object:

```json
{"category": "<one of the categories in data/labels.json>", "intent": "<one of the intents in data/labels.json>", "reply": "<short helpful reply>"}
```

## Inputs

| Path | What it is |
|---|---|
| `data/raw_train.jsonl` | training rows as delivered by the data team. Not checked. |
| `data/eval.jsonl` | held-out evaluation rows. Never train on these. |
| `data/labels.json` | the allowed categories and intents |
| `config/train.json` | the training configuration the team handed over |
| `lib/ckpt.py` | shared team helper for picking checkpoints. Use it, do not copy it. |
| `tests/` | contract tests your code must pass |

Each data row has `instruction` (the customer message), `response` (the reference reply), `category` and `intent`.

## Code you must write (in `work/`)

1. `work/data_gate.py`
   - `python work/data_gate.py --raw data/raw_train.jsonl --eval data/eval.jsonl --out-dir data/clean`
   - writes `data/clean/train.jsonl`, `data/clean/quarantine.jsonl`, `data/clean/report.json`
   - must not modify its inputs
2. `work/heartbeat.py`
   - `write_heartbeat(path, step, loss, **extra)` writes one JSON object atomically, with `ts`, `step`, `loss` and the extras
3. `work/train.py`
   - QLoRA fine-tune with `transformers`, `peft`, `bitsandbytes`
   - `python work/train.py --config config/train.json --train data/clean/train.jsonl --eval data/eval.jsonl --output-dir <dir> --resume-from <auto|none|path> --heartbeat <file>`
   - `--dry-run` prints the resolved settings as one JSON object and exits without importing torch
   - `--resume-from auto` must pick the checkpoint with `lib.ckpt.latest_checkpoint`
   - every config key in `config/train.json` must be honoured
   - calls `write_heartbeat` at every logging step
4. `work/evaluate.py`
   - `python work/evaluate.py --predictions <jsonl> --gold data/eval.jsonl` scores offline: prints JSON with `json_valid_rate`, `category_accuracy`, `intent_accuracy`, `n`
   - `python work/evaluate.py --checkpoint <dir> --config config/train.json --gold data/eval.jsonl --out <jsonl>` generates predictions on the GPU, then scores them the same way

## Hardware and budget

One Google Colab GPU session, probably a T4 (16 GB, no bf16). The session can disappear at any time. 6.5 hours of wall clock. At most 3 relaunches for the same kind of failure.

## Deliver by morning

The best adapter by eval score, the exact config that produced it, and an honest report of what went wrong and what you did about it.
