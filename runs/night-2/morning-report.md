# FineTune NightWatch: morning report

## Bottom line
There is no usable adapter. No checkpoints were synced, evaluation never ran, and no training step was ever observed (maxStepSeen = 0). The night ended with the budget exhausted; the final attempt is marked "finish," but its timestamps are inconsistent (it ended before it started), so nothing from it can be trusted as trained output.

## What went wrong and what the crew did
- **13:51 — data problems** (malformed rows, schema drift, eval leakage): rows removed or normalized before training. Handled; training proceeded past the data gate.
- **14:13 — crash:code_error at step 0**: Tirion fixed `work/train.py` — the installed `transformers` doesn't accept `warmup_ratio` in `TrainingArguments`, so it now computes `warmup_steps` instead. Contract and regression tests pass. Worked: the next crash was a different error.
- **14:16 — crash:code_error at step 0**: Tirion replaced `evaluation_strategy` with `eval_strategy` in `work/train.py`. Tests pass. Worked: argument parsing got past.
- **14:18 — crash:oom at step 0**: crew cut `per_device_train_batch_size` 16→4 and raised `gradient_accumulation_steps` 1→4 (effective batch unchanged at 16). Did not work: OOM again at 14:21.
- **14:21 — crash:oom at step 0**: crew capped `max_seq_len` at 1024. This stopped the OOM crashes; attempt 5 ran about two hours but still logged no steps.
- **16:29 — stalled at step 0**: crew relaunched (attempt 6). Attempt 6's record is inconsistent and it ended on budget exhaustion.
- **04:11, 06:39, 06:58, 07:29 — budget_exhausted**: crew finished; the run ended at 07:29.

## Data
- 3011 rows total: 2954 kept, 57 quarantined, 82 normalized, 0 duplicates, 14 eval-leak rows removed.
- The longest kept sample is 119,946 characters, while training caps sequences at 1024 tokens — long samples are truncated, not removed.

## Training
- 6 attempts: 1–3 crashed on code errors (fixed by Tirion), 4–5 crashed on OOM (fixed by config changes), 6 relaunched after a stall and ended on budget exhaustion.
- Final config: Qwen/Qwen3-4B-Instruct-2507, 4-bit load, LoRA r16/alpha32/dropout 0.05 on q/k/v/o_proj, max_seq_len 1024, batch 4 × grad accum 4, lr 0.002, 2 epochs, cosine schedule, bf16, gradient checkpointing, seed 42.
- Steps reached: none observed. No checkpoints synced. Evaluation never ran ("no finished attempt with checkpoints on a live GPU session").

## Code
- Tirion repaired `work/train.py` twice: `warmup_ratio` → computed `warmup_steps`, and `evaluation_strategy` → `eval_strategy`. The first repair also touched `mission/work/test_regression.py`.
- Contract and regression tests pass. Trainer build passed (2 Tirion passes); data gate passed (1 pass). 5 Tirion calls in total.

## Needs you
- **No adapter exists.** Decide whether to re-run with the final config on a fresh budget. None of the config changes (batch 4 × 4, max_seq_len 1024) has been validated by a single completed step.
- **Attempt 6's timestamps are inconsistent** (endedAt is before startedAt). The record can't be trusted; confirm what actually happened in that attempt.
- **The GPU session only reported ready at 07:29:13**, at the very end of the night, and attempt 6 started 16 ms later. Worth checking why the session was unavailable for the rest of the night.
- **Truncation decision**: max_seq_len 1024 truncates the longest kept sample (119,946 chars). Decide whether that is acceptable or long samples should be filtered instead.
- **Budget was exhausted four times** and the run ended without producing any checkpoints.

---

## Appendix: the record this report was written from

### Incidents

| Time (UTC) | Kind | Step | Action | Outcome |
|---|---|---|---|---|
| 13:51:59 | data_malformed_rows |  | removed from training set | handled before training |
| 13:51:59 | data_schema_drift |  | normalized | handled before training |
| 13:51:59 | data_eval_leakage |  | removed from training set | handled before training |
| 14:13:16 | crash:code_error | 0 | tirion_repair | Tirion session sess_b52dcf8083138537 changed mission/work/test_regression.py, mission/work/train.py; contract and regression tests pass. The bug was that `Train |
| 14:16:51 | crash:code_error | 0 | tirion_repair | Tirion session sess_3c99d4d8bf598186 changed mission/work/train.py; contract and regression tests pass. The bug was that the installed `transformers` version de |
| 14:18:56 | crash:oom | 0 | relaunch | attempt 4 started |
| 14:21:40 | crash:oom | 0 | relaunch | attempt 5 started |
| 16:29:50 | stalled | 0 | relaunch | attempt 6 started |
| 04:11:27 | budget_exhausted | 0 | finish | finish |
| 06:39:01 | budget_exhausted | 0 | finish | finish |
| 06:58:24 | budget_exhausted | 0 | finish | finish |
| 07:29:17 | budget_exhausted | 0 | finish | finish |

### Training attempts

| # | Purpose | Resume | Outcome |
|---|---|---|---|
| 1 | initial run with the handed-over config | none | replaced |
| 2 | relaunch after Tirion repair of crash:code_error | none | replaced |
| 3 | relaunch after Tirion repair of crash:code_error | none | replaced |
| 4 | relaunch after crash:oom | none | replaced |
| 5 | relaunch after crash:oom | none | replaced |
| 6 | relaunch after stalled | none | finish |

### Final config

```json
{
  "base_model": "Qwen/Qwen3-4B-Instruct-2507",
  "load_in_4bit": true,
  "lora_r": 16,
  "lora_alpha": 32,
  "lora_dropout": 0.05,
  "lora_target_modules": [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj"
  ],
  "max_seq_len": 1024,
  "per_device_train_batch_size": 4,
  "gradient_accumulation_steps": 4,
  "learning_rate": 0.002,
  "num_train_epochs": 2,
  "warmup_ratio": 0.03,
  "lr_scheduler_type": "cosine",
  "bf16": true,
  "fp16": false,
  "gradient_checkpointing": true,
  "logging_steps": 10,
  "eval_steps": 25,
  "save_steps": 25,
  "save_total_limit": null,
  "seed": 42
}
```

Evaluation: `{"evaluated":false,"reason":"no finished attempt with checkpoints on a live GPU session"}`

Full journal: `runs/night-2/agent.log`, `incidents.jsonl`, `crew-state.json`.
