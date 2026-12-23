# FineTune NightWatch: morning report

## Bottom line
There is a usable adapter candidate: attempt 1 (the handed-over config) finished at step 740, and 20 checkpoints are synced, latest `a1-checkpoint-720`. However, nothing was evaluated — the eval step reported "no finished attempt with checkpoints on a live GPU session" — so the adapter's quality is unverified. The planned half-learning-rate comparison run was stopped early after repeated session losses.

## What went wrong and what the crew did
- **09:24** — Data gate found malformed rows, schema drift, and eval leakage. Malformed and leaked rows were removed, drifted rows normalized. It worked: the gate passed and training started.
- **11:20** — Attempt 1 finished at step 740. The crew started attempt 2 with half the learning rate (1e-4) as a comparison run. Attempt 1 worked; attempt 2 did not finish.
- **11:45–11:49** — The GPU session was lost three times during attempt 2 (11:45:44, 11:47:17, 11:48:50). The crew opened a new session each time. It did not hold.
- **11:50** — Session lost again; the crew stopped the run. Attempt 2 ended in "stop" with checkpoints synced only through step 70.

## Data
- 3,011 rows in, 2,954 kept.
- 57 rows quarantined/removed; 14 rows removed for eval leakage; 0 duplicates.
- 82 rows normalized for schema drift.
- Flag: the longest kept row is 119,946 chars, far beyond the 512-token max sequence length, so it will be truncated. The gate passed anyway.

## Training
- 2 attempts, both from scratch (no resume).
- Attempt 1: handed-over config, ran 09:25–11:20 (~1h55m), finished at step 740. 20 checkpoints synced (45 through 720).
- Attempt 2: same config with learning rate halved to 1e-4, ran 11:20–11:50 (~30 min), stopped after session losses. Checkpoints synced: 10, 35, 70. (The session-lost events are logged at step 740, which does not match attempt 2's synced checkpoints — unclear whether the step counter carried over from attempt 1.)
- Final config (attempt 2's): Qwen/Qwen3-4B-Instruct-2507, 4-bit, LoRA r=16 / alpha=32 / dropout=0.05 on q/k/v/o projections, max_seq_len 512, batch 1 × grad accum 8, lr 1e-4, 2 epochs, cosine schedule, fp16 with bf16 off, seed 42.

## Code
- Tirion was called 0 times. The data gate and trainer both passed with no Tirion passes and no sessions.
- No code was written or repaired, and no tests were run. There is nothing code-related to verify from this night.

## Needs you
- **Evaluate the attempt-1 checkpoints.** Nothing was evaluated; the recorded reason is "no finished attempt with checkpoints on a live GPU session." Until then, the adapter's quality is unknown.
- **Decide whether to rerun the half-LR comparison.** It was stopped after ~30 minutes with checkpoints only through step 70, so there is no comparison result.
- **The repeated session losses are unexplained.** Three losses in five minutes (11:45–11:49) with no cause recorded. Still unresolved.
- **Confirm fp16 is intended.** The T4 supports bf16, but the config runs fp16 with bf16 off. This was in the handed-over config, not changed overnight.
- **Confirm truncation is intended** for the 119,946-char row given max_seq_len 512.

---

## Appendix: the record this report was written from

### Incidents

| Time (UTC) | Kind | Step | Action | Outcome |
|---|---|---|---|---|
| 09:24:57 | data_malformed_rows |  | removed from training set | handled before training |
| 09:24:57 | data_schema_drift |  | normalized | handled before training |
| 09:24:57 | data_eval_leakage |  | removed from training set | handled before training |
| 11:20:37 | finished | 740 | finish | attempt 2 started |
| 11:45:44 | session_lost | 740 | new_session | new_session |
| 11:47:17 | session_lost | 740 | new_session | new_session |
| 11:48:50 | session_lost | 740 | new_session | new_session |
| 11:50:19 | session_lost | 740 | stop | stop |

### Training attempts

| # | Purpose | Resume | Outcome |
|---|---|---|---|
| 1 | initial run with the handed-over config | none | finished |
| 2 | comparison run with half the learning rate | none | stop |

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
  "max_seq_len": 512,
  "per_device_train_batch_size": 1,
  "gradient_accumulation_steps": 8,
  "learning_rate": 0.0001,
  "num_train_epochs": 2,
  "warmup_ratio": 0.03,
  "lr_scheduler_type": "cosine",
  "bf16": false,
  "fp16": true,
  "gradient_checkpointing": true,
  "logging_steps": 1,
  "eval_steps": 25,
  "save_steps": 5,
  "save_total_limit": 2,
  "seed": 42
}
```

Evaluation: `{"evaluated":false,"reason":"no finished attempt with checkpoints on a live GPU session"}`

Full journal: `runs/submission-night-2/agent.log`, `incidents.jsonl`, `crew-state.json`.
