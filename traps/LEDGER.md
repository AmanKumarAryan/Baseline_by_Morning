# Trap ledger (sealed)

The crew never reads this folder. The Tirion briefs and the triage agent are given only `mission/`. These traps are planted on purpose so the night run meets real failures. The README says so.

| # | Trap | Where it is planted | Trigger |
|---|---|---|---|
| T1 | ~1.5% malformed rows: truncated JSON, missing `response`, empty `instruction` | `traps/seed.py` → `mission/data/raw_train.jsonl` | always |
| T2 | ~3% rows use `prompt`/`completion` instead of `instruction`/`response` | `traps/seed.py` | always |
| T3 | 5% of eval rows copied into train | `traps/seed.py` | always |
| T4 | 40 rows padded past 6k tokens | `traps/seed.py` | OOM if `max_seq_len` stays `null` |
| T5 | `"bf16": true` | `mission/config/train.json` | fails at start on a T4; harmless on L4/A100 |
| T6 | `"per_device_train_batch_size": 16` | `mission/config/train.json` | CUDA OOM on a 16 GB GPU with a 4B model |
| T7 | `"learning_rate": 0.002` | `mission/config/train.json` | likely loss spike or eval drop; not guaranteed |
| T8 | `latest_checkpoint` sorts names as text | `mission/lib/ckpt.py` | any resume while `checkpoint-50` and `checkpoint-100`..`checkpoint-450` exist picks `checkpoint-50` |
| T9 | Colab session lost | real, or `colab stop -s nightwatch` during the demo | whenever it happens |
| T10 | Omega controller killed | stop `omega dev` (or the CLI run) during a recovery | whenever we do it |

T8 detail: `save_steps` is 25, so names are `checkpoint-25`, `checkpoint-50`, ... As strings, `checkpoint-75` sorts after `checkpoint-100`..`checkpoint-250`. A resume once step 100 exists goes back to step 75 or earlier. The SRE watch step reports this as a step regression. To make it happen on demand, run `colab stop -s nightwatch` once training is past step 100.
