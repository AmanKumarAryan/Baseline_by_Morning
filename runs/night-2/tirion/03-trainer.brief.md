You are the Builder on an overnight fine-tuning crew. Nobody is awake to answer questions; make sensible choices and state them.

## Your task: write work/heartbeat.py, work/train.py and work/evaluate.py

Write the three files exactly as MISSION.md describes. Requirements beyond the mission text:
- `train.py` reads every key of `config/train.json` and passes it to the trainer. `max_seq_len: null` means no truncation.
- Train on chat-formatted examples: the user turn is the customer message; the assistant turn is the JSON object built from the row's `category`, `intent` and `response` (as `reply`). Compute the loss on the assistant turn only.
- Evaluate on `--eval` every `eval_steps`, save every `save_steps`, and keep `load_best_model_at_end` off so checkpoints stay as saved.
- `--resume-from auto` resolves the checkpoint with `lib.ckpt.latest_checkpoint(output_dir)`; `none` starts fresh; any other value is a checkpoint path.
- Call `write_heartbeat` at every logging step with `step`, `loss`, `learning_rate`, `epoch` and `gpu_mem_gb`.
- `evaluate.py --checkpoint` loads the base model in 4-bit plus the adapter, generates greedily (max 256 new tokens) for each eval row, writes one JSON line per row with `instruction` and `output`, then scores. Offline scoring strips a ```json fence before parsing.

Contract tests: `python3 -m unittest -v tests.test_trainer`

## Rules for this task

- Work only inside the mission folder you were started in.
- You may create or edit files in `work/`. Do not edit `tests/`, `data/`, `config/`, `MISSION.md` or anything outside the mission folder. Edits there are reverted and your work is rejected.
- No network access. Do not install packages. The laptop has Python 3 with the standard library only, so the contract tests must pass without torch.
- Heavy imports (torch, transformers, peft, bitsandbytes, datasets) go inside functions, never at module top level.
- When you finish, run the contract tests named below and report the result in one short paragraph.

## Notes from the night lead

Night plan — QLoRA fine-tune, Qwen3-4B on a T4, 6.5 hours left, fresh start (not resumed).

1. Order of work: data audit first, then a short smoke run (a few steps) to verify memory and loss behavior, then the full run, then eval and checkpoint review — keep a time buffer before the 6.5 hours run out.
2. Data check: scan the 3,011 rows for duplicates, empty or malformed samples, and rows that don't map cleanly to one of the 11 categories or 27 intents.
3. Data check: look at the distribution across the 27 intents for imbalance; note rare intents so later eval numbers aren't misleading.
4. Data check: measure the token-length distribution of prompt+response pairs — the config leaves max_seq_len null, and we need a real cap before training.
5. Data check: carve out an eval split before training starts, and confirm every sample is formatted to the Qwen3 chat template.
6. Risky setting: bf16=true on a T4. T4 is Turing-generation and has no bf16 support, so this will error or force a fallback; I'd watch the first steps for dtype errors and flag that fp16 is what this GPU needs.
7. Risky setting: max_seq_len=null means unbounded sequence lengths; one long sample can OOM the run mid-night. I'd watch the first batches that contain long samples.
8. Risky setting: batch size 16 with gradient accumulation 1 is aggressive for a 4B model on a T4. I'd watch VRAM and step time in the smoke run; if the batch has to come down, accumulation should rise to keep the effective batch size.
9. Risky setting: learning rate 0.002 is high for LoRA. I'd watch the losses logged every 10 steps for divergence or NaNs in the first minutes of real training.
10. Risky setting: save_total_limit=null means checkpoints accumulate without bound; I'd watch Colab disk space across the night.
11. For the Builder: use fp16 (with loss scaling) instead of bf16, keep gradient checkpointing on, set a sequence cap from the measured lengths, and make training resumable from a checkpoint since we're starting fresh with a fixed deadline.
12. For the Builder: log loss and eval metrics at the configured steps, and if loss diverges early, stop and report rather than burn the remaining hours on a broken run.

Note: I can't change the handed-over config myself — items 6–10 are what I'd watch for and escalate to the ML engineer.

## Your previous attempt failed these contract tests

Fix the code so they pass.

```
test_offline_scoring (tests.test_trainer.EvaluateContract.test_offline_scoring) ... ERROR
test_write_heartbeat (tests.test_trainer.HeartbeatContract.test_write_heartbeat) ... ok
test_dry_run_does_not_import_torch (tests.test_trainer.TrainContract.test_dry_run_does_not_import_torch) ... ok
test_dry_run_honours_config (tests.test_trainer.TrainContract.test_dry_run_honours_config) ... ERROR
test_resume_auto_uses_team_helper (tests.test_trainer.TrainContract.test_resume_auto_uses_team_helper) ... ok

======================================================================
ERROR: test_offline_scoring (tests.test_trainer.EvaluateContract.test_offline_scoring)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/home/spidysenpai/Documents/Hackathon/baseline-by-morning/mission/tests/test_trainer.py", line 90, in test_offline_scoring
    scores = json.loads(result.stdout.strip().splitlines()[-1])
  File "/usr/lib/python3.14/json/__init__.py", line 352, in loads
    return _default_decoder.decode(s)
           ~~~~~~~~~~~~~~~~~~~~~~~^^^
  File "/usr/lib/python3.14/json/decoder.py", line 345, in decode
    obj, end = self.raw_decode(s, idx=_w(s, 0).end())
               ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/json/decoder.py", line 363, in raw_decode
    raise JSONDecodeError("Expecting value", s, err.value) from None
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)

======================================================================
ERROR: test_dry_run_honours_config (tests.test_trainer.TrainContract.test_dry_run_honours_config)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/home/spidysenpai/Documents/Hackathon/baseline-by-morning/mission/tests/test_trainer.py", line 52, in test_dry_run_honours_config
    resolved = self.dry_run("--resume-from", "none")
  File "/home/spidysenpai/Documents/Hackathon/baseline-by-morning/mission/tests/test_trainer.py", line 49, in dry_run
    return json.loads(result.stdout.strip().splitlines()[-1])
           ~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/json/__init__.py", line 352, in loads
    return _default_decoder.decode(s)
           ~~~~~~~~~~~~~~~~~~~~~~~^^^
  File "/usr/lib/python3.14/json/decoder.py", line 345, in decode
    obj, end = self.raw_decode(s, idx=_w(s, 0).end())
               ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.14/json/decoder.py", line 363, in raw_decode
    raise JSONDecodeError("Expecting value", s, err.value) from None
json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)

----------------------------------------------------------------------
Ran 5 tests in 0.081s

FAILED (errors=2)
```

## MISSION.md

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
