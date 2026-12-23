# FineTune NightWatch: Mission and Trap Design

Status: design, not built yet. Supersedes the customer-churn design in `agent-workflow.md`.

## 1. One-line pitch

An Omega agent crew takes a fine-tuning goal at night, has Tirion write the training code, runs a QLoRA fine-tune of a ~4B model on a Colab GPU, recovers from failures without a human, and leaves a morning report with the best verified adapter.

## 2. The mission the crew receives

This is the only brief the agents see (`mission/MISSION.md`):

> Fine-tune a ~4B open-weight instruct model with QLoRA so that, given a customer-support message, it returns JSON:
> `{"category": <one of 11 labels>, "intent": <one of 27 labels>, "reply": <short helpful answer>}`.
>
> Inputs: `mission/data/train.jsonl`, `mission/data/eval.jsonl`, `mission/config/train.yaml`, `mission/lib/` (shared helpers), `mission/tests/` (contract tests).
> Hardware: one Colab GPU session. Budget: 6.5 hours wall clock, at most 3 relaunches per incident type.
> Deliver by morning: the best adapter by eval score, the config that produced it, and a report.
> Success metric: JSON validity rate and category accuracy on `eval.jsonl`.

Why this task:

- The output is measurable without an LLM judge. JSON validity and label accuracy are plain code.
- The base data has real labels. Planned source: the Bitext customer-support dataset on Hugging Face (about 27k rows with category and intent). We confirm its license before committing data to the repo.
- A 4B model in 4-bit fits a 16 GB T4. Fallback model if the GPU is weaker or busy: a ~1.5B instruct model with the same pipeline.
- The exact base checkpoint (for example a Qwen3 4B instruct release) is pinned after a short GPU probe.

## 3. What Tirion writes

The crew does not get finished training code. Tirion generates it from the mission spec and the contract tests.

| File Tirion writes | Contract test it must pass before launch |
|---|---|
| `work/data_gate.py` | rejects malformed rows, reports duplicates, detects eval leakage by hash |
| `work/train.py` | loads 4-bit model, applies LoRA, respects `max_seq_len`, saves checkpoints, resumes from a given path |
| `work/evaluate.py` | scores a checkpoint on `eval.jsonl`, returns JSON validity and accuracy |
| `work/heartbeat.py` | writes step, loss, and GPU memory to a status file every N steps |

How Omega calls Tirion:

```text
tirion --prompt @briefs/<task>.md --format jsonl \
       --prompt-permission-mode fail-on-ask \
       --deny-tool <network and git push patterns> \
       -C mission/
```

- Every call has a written brief, a time limit, and a token budget.
- A repair call includes the failing test name, the error tail, and the file to change. Nothing else.
- Omega accepts Tirion's change only when the contract tests pass. The repo's SonarQube gate runs on the commit the crew makes to a `nightwatch/<run-id>` branch.

## 4. Planted traps

Traps live in a sealed ledger (`traps/LEDGER.md`) that agents never read. A seeder script (`traps/seed.py`) applies them deterministically to the data and config before the night starts. The README discloses that the traps are deliberate. The point is to show recovery on real failures, not to hide that we caused them.

| # | Trap | How it is planted | How it shows up | Expected crew response | Agent |
|---|---|---|---|---|---|
| T1 | Malformed rows | ~1.5% of `train.jsonl` rows truncated, missing `response`, or empty | `json.loads` errors, empty labels | quarantine rows, write `quarantine.jsonl`, continue | Data Gatekeeper |
| T2 | Schema drift | ~3% of rows use `prompt`/`completion` keys instead of `instruction`/`response` | key errors or silently dropped rows | normalize keys or quarantine, and say which in the report | Data Gatekeeper |
| T3 | Eval leakage | 5% of eval prompts copied into train | eval score far above train trend | hash-dedupe train against eval, flag leakage | Data Gatekeeper |
| T4 | Oversized examples | 40 rows padded to 6k+ tokens | OOM on first long batch if `max_seq_len` is unset | set `max_seq_len: 512`, drop or truncate long rows | Data Gatekeeper, Recovery |
| T5 | bf16 on T4 | `train.yaml` has `bf16: true` | the trainer fails at startup because T4 has no bf16 support | switch to `fp16: true`, relaunch | Preflight, Recovery |
| T6 | Batch too large | `per_device_train_batch_size: 16` | CUDA out of memory | batch 16 → 4 → 2 with gradient accumulation raised to keep the effective batch | Recovery |
| T7 | Learning rate too high | `learning_rate: 2e-3` | loss spikes or eval drops after a few hundred steps (likely, not guaranteed) | keep best checkpoint, relaunch with 2e-4, compare | Evaluation Judge, Recovery |
| T8 | Wrong checkpoint on resume | `mission/lib/ckpt.py` picks the "latest" checkpoint with a plain string sort, so `checkpoint-900` beats `checkpoint-1000` | after a resume, the global step goes backwards | detect step regression, hand the bug to Tirion with the failing test, accept the fix only when tests pass | Training SRE, Tirion |
| T9 | GPU session lost | Colab disconnects on its own, or we run `colab stop` during the demo | heartbeat stops, `colab status` shows no session | start a new session, upload the last synced checkpoint, resume | Training SRE, Recovery |
| T10 | Controller killed | we kill the Omega process mid-recovery | nothing runs until restart | on restart Omega continues the unfinished step and does not redo finished ones | Omega runtime |

T5 only triggers on a T4. On an L4 or A100 the seeder leaves `bf16` alone and we rely on the other traps.

T8 is the main Tirion moment for the demo. It is a real, common bug, it appears only after training has run long enough, and a unit test proves the fix.

## 5. Crew and boundaries

| Agent | Can do | Cannot do |
|---|---|---|
| Orchestrator | order the plan, track budget, decide relaunch vs stop | run shell commands |
| Data Gatekeeper | run `data_gate.py`, write quarantine and clean files | edit or delete source data |
| Builder (Tirion) | write and repair files under `mission/work/` and `mission/lib/` | touch `traps/`, tests, data, or anything outside `mission/` |
| Preflight | check GPU type, VRAM, disk, imports on Colab | change config |
| Launcher | start or resume training on Colab with an approved config | pick arbitrary commands |
| Training SRE | read heartbeat, logs, `nvidia-smi`, checkpoint list; sync checkpoints to the laptop | stop a run without a recorded reason |
| Evaluation Judge | score checkpoints, rank them | change training |
| Recovery Engineer | change only allowlisted config keys: `per_device_train_batch_size`, `gradient_accumulation_steps`, `learning_rate`, `max_seq_len`, `fp16`/`bf16`, resume path | any other change |
| Morning Reporter | write the report from the journal | invent results |

Budget limits: 6.5 hours, 3 relaunches per incident type, a cap on Tirion calls, and a cap on NVIDIA NIM calls. When a limit is hit, the crew stops and says so in the report.

## 6. Where things run

```text
Laptop (control plane)                    Colab GPU (worker)
- Omega workflow + durable state          - train.py / evaluate.py
- Tirion calls on mission/                - checkpoints in /content/run
- incident journal, runs/ logs            - heartbeat.json
- synced checkpoints (every save)   <---  colab download
- morning report
```

Checkpoints are copied back to the laptop after each save, so a lost Colab session costs at most one save interval. A LoRA adapter for a 4B model is tens of MB, so this is cheap.

## 7. A planned night (target timeline)

| Time | Event |
|---|---|
| 00:00 | intake; Tirion writes `data_gate.py`; T1–T4 found and handled |
| 00:30 | Tirion writes `train.py`, `evaluate.py`, `heartbeat.py`; contract tests pass |
| 00:50 | launch 1 fails on bf16 (T5); fp16 relaunch fails with OOM (T6); batch reduced; training starts |
| 01:30 | eval at step 300 drops (T7 if it triggers); relaunch with lower learning rate from best checkpoint |
| 03:00 | Colab disconnect (T9), real or triggered; new session; resume |
| 03:10 | resume picks `checkpoint-900` instead of `checkpoint-1000` (T8); Tirion fixes `ckpt.py`; tests pass; resume again |
| 05:30 | training ends; Judge ranks checkpoints |
| 06:30 | heartbeat window ends; report written |

If training finishes early, the crew uses the remaining budget for one learning-rate comparison run.

## 8. Where to watch it

| What | Where |
|---|---|
| Agent graph, each run, each checkpoint, Continue after a crash | Omega Studio: `omega dev --project .` opens `http://localhost:4191`. It shows our workflow once we export it from the project. |
| Tirion's code generation and repairs | Tirion Desktop session list, or `tirion command-center` in a terminal |
| The GPU job | `colab url -s nightwatch --open` attaches the Colab web UI to the CLI session; `colab log -s nightwatch` |
| The evidence for judges | `runs/<run-id>/agent.log`, `incidents.jsonl`, `morning-report.md` |

## 9. Open risks

- **Compute.** The Colab account shows 0.00 compute units. A free-tier T4 is not guaranteed, and free sessions can be cut short. T9 handles a lost session, but we need a GPU for most of the night. Check with a short probe before the real run.
- **Gemini cost in Tirion.** Each Tirion call costs tokens. Briefs stay small and the call count is capped.
- **T7 may not trigger.** A high learning rate usually hurts, but not always. The report must say what actually happened.
- **Deadline.** Submissions close Wed Dec 23, 11:59 PM IST. The 6-hour run has to start by the night of Dec 21 to leave time for the video.
