# FineTune NightWatch: morning report

_The reporter model did not answer, so this report was written from the record without it._

## Bottom line
The crew worked 6.28 of 7 hours, reached training step 410, logged 21 incidents and paused 3 times.
Evaluation: {"evaluated":false,"scores":[{"attempt":3,"evaluated":false,"reason":"no GPU for the morning evaluation: [colab] Creating session 'nightwatch'...\n\n[colab] Backend returned HTTP 503 while allocating T4. If this is a newly entitled or first-time Colab account, open https://colab.research.google.com/ once in a browser to accept the Colab Terms of Service. Otherwise, capa"}],"reason":"no checkpoint could be scored"}

---

## Appendix: the record this report was written from

### Incidents

| Time (UTC) | Kind | Step | Action | Outcome |
|---|---|---|---|---|
| 14:11:26 | data_malformed_rows |  | removed from training set | handled before training |
| 14:11:26 | data_schema_drift |  | normalized | handled before training |
| 14:11:26 | data_eval_leakage |  | removed from training set | handled before training |
| 14:23:07 | session_lost | 0 | new_session | attempt 2 started |
| 14:53:11 | session_lost | 0 | new_session | continue |
| 15:30:36 | session_lost | 361 | new_session | upload of /home/spidysenpai/Documents/Hackathon/baseline-by-morning/runs/submission-night-9/mission.tar.gz failed: [colab] Upload failed: ('Connection aborted.' |
| 15:45:08 | session_lost | 410 | new_session | colab exec gave no result (exit 1): …hile data:                                                │
│ ❱ 378 │   │   │   │   bytes_sent = self._send(data)           |
| 15:59:28 | session_lost | 410 | cooldown | cooldown |
| 16:10:57 | session_lost | 410 | new_session | colab exec gave no result (exit 1): …hile data:                                                │
│ ❱ 378 │   │   │   │   bytes_sent = self._send(data)           |
| 16:25:30 | session_lost | 410 | new_session | colab exec gave no result (exit 1): …hile data:                                                │
│ ❱ 378 │   │   │   │   bytes_sent = self._send(data)           |
| 16:38:13 | session_lost | 410 | new_session | colab exec gave no result (exit 1): …hile data:                                                │
│ ❱ 378 │   │   │   │   bytes_sent = self._send(data)           |
| 16:50:34 | session_lost | 410 | cooldown | cooldown |
| 17:11:21 | session_lost | 410 | new_session | cooldown |
| 17:54:36 | session_lost | 410 | new_session | upload of /home/spidysenpai/Documents/Hackathon/baseline-by-morning/runs/submission-night-9/checkpoints/a2-checkpoint-360.tar failed: [colab] Upload failed: ('C |
| 17:58:12 | crash:killed | 0 | cooldown | cooldown |
| 18:08:38 | session_lost | 410 | new_session | upload of /home/spidysenpai/Documents/Hackathon/baseline-by-morning/runs/submission-night-9/checkpoints/a2-checkpoint-360.tar failed: [colab] Upload failed: ('C |
| 18:24:28 | crash:killed | 0 | relaunch | attempt 3 started |
| 19:30:11 | session_lost | 410 | cooldown | cooldown |
| 19:40:32 | session_lost | 410 | new_session | cooldown |
| 20:02:40 | session_lost | 410 | new_session | cooldown |
| 20:24:02 | budget_exhausted | 410 | finish | finish |

### Training attempts

| # | Purpose | Resume | Outcome |
|---|---|---|---|
| 1 | initial run with the handed-over config | none | replaced |
| 2 | resume on a new GPU session after session_lost | none | replaced |
| 3 | relaunch after crash:killed | none | stopped at morning |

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
  "learning_rate": 0.0002,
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

Evaluation: `{"evaluated":false,"scores":[{"attempt":3,"evaluated":false,"reason":"no GPU for the morning evaluation: [colab] Creating session 'nightwatch'...\n\n[colab] Backend returned HTTP 503 while allocating T4. If this is a newly entitled or first-time Colab account, open https://colab.research.google.com/ once in a browser to accept the Colab Terms of Service. Otherwise, capa"}],"reason":"no checkpoint could be scored"}`

Full journal: `runs/submission-night-9/agent.log`, `incidents.jsonl`, `crew-state.json`.
