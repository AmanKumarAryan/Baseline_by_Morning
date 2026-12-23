# FineTune NightWatch: morning report

Run `submission-night-1`, 2026-12-20 08:28:27 → 09:11:21 UTC (~43 min). GPU: Tesla T4, 14.6 GB VRAM, ready 08:29:39.

## Bottom line
There is no usable adapter. Three training attempts all died at step 0 — two CUDA OOM, one stalled — and `maxStepSeen` is 0 with `syncedCheckpoints` empty. Nothing was evaluated, so there is no quality number to report at all. The data gate and trainer gate both passed, but that only means the inputs and the launch were clean, not that training produced anything.

## What went wrong and what the crew did
- **08:28:52 — malformed rows.** Removed from the training set. Handled before training; no effect on the run.
- **08:28:52 — schema drift.** 82 rows normalized. Handled before training.
- **08:28:52 — eval leakage.** 14 rows removed from the training set. Handled before training.
- **08:32:07 — CUDA OOM at step 0 (attempt 1).** Rotary embedding allocation failed with ~768 MiB free of 14.56 GiB. Crew cut `per_device_train_batch_size` 16 → 4 and raised `gradient_accumulation_steps` 1 → 16, keeping effective batch at 64. **Did not work** — attempt 2 OOM'd ~2.4 min later.
- **08:34:31 — CUDA OOM at step 0 (attempt 2).** Single 26.23 GiB allocation inside SDPA attention; `max_seq_len` was null, so sequences ran at full model context. Crew capped `max_seq_len` at 1024, halved batch to 2, raised grad accum to 32 (effective batch still 64). **Partially worked** — attempt 3 launched and ran ~37 min without OOM, but never left step 0.
- **09:11:19 — stalled at step 0.** Crew stopped the run. No further recovery attempted.

The crew explicitly declined to call a code repair on both OOMs, judging the tracebacks to be entirely in transformers/torch rather than in `work/` or `lib/`. That judgement was never tested by a successful step.

## Data
- 3011 rows in, **2954 kept**, 57 quarantined, 82 normalized, 0 duplicates, 14 eval-leakage rows removed.
- The arithmetic (3011 − 57 = 2954) is consistent with the 14 leaked rows sitting inside the 57 quarantined, but the fact sheet does not state this — treat it as unconfirmed.
- Longest kept example is **119,946 characters**, while the final config caps `max_seq_len` at 1024. The sheet does not say how many kept rows exceed that cap or what happens to them.

## Training
- **3 attempts, 0 steps completed.**
  1. 08:29:40 → 08:32:07, handed-over config, OOM at step 0.
  2. 08:32:07 → 08:34:31, batch 4 / accum 16, OOM at step 0.
  3. 08:34:31 → 09:11:19, batch 2 / accum 32 / seq 1024, stalled at step 0, stopped.
- **No config worked.** The final config is the best-known starting point, not a validated one: `Qwen3-4B-Instruct-2507`, 4-bit, LoRA r=16 / alpha=32 / dropout 0.05 on q,k,v,o, `max_seq_len` 1024, batch 2 × accum 32, lr 2e-3 cosine, 2 epochs, warmup 0.03, bf16 on, gradient checkpointing on, seed 42.
- With `logging_steps=10`, attempt 3 would have logged by step 10. It did not, so it made no measurable progress in 37 minutes.

## Code
Nothing. `tirionCalls` is 0 and both the data gate and trainer gate report `tirionPasses: 0` with no sessions. No code was written or repaired, and no tests were run. The claim that no bug exists in `work/` or `lib/` is an inference from tracebacks, not a verified result.

## Needs you
- **Nothing is working yet.** The core open problem is unchanged: a 4B model on a 14.6 GB T4 never completed a single step. The crew's two fixes addressed memory allocation but not the stall.
- **Why attempt 3 stalled is unknown.** The sheet records "stalled" with no diagnostic. Whether it hung, thrashed on CPU offload, or was simply slow to the first step is not answered. This needs a look at the attempt-3 log before another relaunch.
- **Sequence cap vs. data length.** `max_seq_len=1024` against a longest kept example of ~120k characters. You need to decide whether to truncate, filter, or pack — and how much of the 2954 kept rows that touches.
- **bf16 was never exercised.** The config sets bf16 on and fp16 off, and the sheet reports the GPU as bf16-capable, but since no step completed, that path was never actually run. Worth confirming before the next attempt.
- **Learning rate 2e-3** on a r=16 LoRA is aggressive and has never been validated by a single step. Your call on whether to keep it.
- **No checkpoint has ever been synced**, so there is no fallback artifact and no eval baseline. Any next run starts from zero.

---

## Appendix: the record this report was written from

### Incidents

| Time (UTC) | Kind | Step | Action | Outcome |
|---|---|---|---|---|
| 08:28:52 | data_malformed_rows |  | removed from training set | handled before training |
| 08:28:52 | data_schema_drift |  | normalized | handled before training |
| 08:28:52 | data_eval_leakage |  | removed from training set | handled before training |
| 08:32:07 | crash:oom | 0 | relaunch | attempt 2 started |
| 08:34:31 | crash:oom | 0 | relaunch | attempt 3 started |
| 09:11:19 | stalled | 0 | stop | stop |

### Training attempts

| # | Purpose | Resume | Outcome |
|---|---|---|---|
| 1 | initial run with the handed-over config | none | replaced |
| 2 | relaunch after crash:oom | none | replaced |
| 3 | relaunch after crash:oom | none | stop |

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
  "per_device_train_batch_size": 2,
  "gradient_accumulation_steps": 32,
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

Full journal: `runs/submission-night-1/agent.log`, `incidents.jsonl`, `crew-state.json`.
