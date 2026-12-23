# FineTune NightWatch

An overnight agent crew for LLM fine-tuning. You hand it a fine-tuning job before bed. It has Tirion write the training code, runs a QLoRA fine-tune on a Colab GPU, watches it all night, fixes what breaks, resumes from checkpoints when the GPU disappears, and leaves you a morning report.

Built for the [Night Shift hackathon](https://www.wemakedevs.org/hackathons/nightshift) (Sonar × Future AGI × WeMakeDevs). Code written with **Tirion**, agents run on **Omega**, code checked by **SonarQube Cloud**.

## The chore

Fine-tunes run for hours and fail while nobody is watching: out-of-memory on the first batch, a library API that changed, bad rows in the data, a GPU session that vanishes at 3 AM. In the morning you find a dead process and no checkpoint. NightWatch does the babysitting.

## The crew

The whole night is one Omega workflow graph (`src/nightwatch/workflow.ts`), visible in Omega Studio:

```
intake → night lead plans → [Tirion writes data_gate.py ⇄ contract tests] → data gatekeeper cleans data
→ [Tirion writes train/evaluate/heartbeat ⇄ contract tests] → GPU preflight on Colab → launch
→ [SRE watches → night SRE decides → recovery engineer acts]  (loops until the night's budget ends)
→ evaluation judge → facts → morning reporter → report
```

| Role | What it does |
|---|---|
| **Night lead** (LLM agent) | Reads the mission and the handed-over config, writes the plan and flags risky settings. |
| **Builder** (Tirion, headless) | Writes all training code in `mission/work/` from `MISSION.md` and the contract tests. Repairs code defects found during the night. |
| **Data gatekeeper** | Runs Tirion's `data_gate.py`: quarantines malformed rows, normalizes drifted schemas, removes eval leakage. |
| **SRE watcher** | Polls the Colab trainer: heartbeat, loss, GPU memory, checkpoints. Classifies crashes (OOM, code error, bf16, divergence, lost session, stall). |
| **Night SRE** (LLM agent) | Picks one action from an allowlist for each incident. |
| **Recovery engineer** | Checks the decision against the allowlist and carries it out: relaunch with allowed config changes, hand a code defect to Tirion, open a new GPU session and restore the last checkpoint, or pause and retry. |
| **Evaluation judge** | Scores finished checkpoints (JSON validity, category and intent accuracy). |
| **Morning reporter** (LLM agent) | Writes the handover from the record only, honest about failures. |

### Guardrails

- The SRE may change only `per_device_train_batch_size`, `gradient_accumulation_steps`, `learning_rate`, `max_seq_len`, `fp16`/`bf16`, `gradient_checkpointing`, within fixed ranges (`src/nightwatch/policy.ts`). Anything else falls back to a deterministic rule.
- Tirion may edit only `mission/work/` and `mission/lib/`. Edits to tests, data or config are reverted. A repair counts only if the contract tests (and its own regression test) pass; otherwise the code is rolled back.
- The night has a fixed length. Before morning, "stop" becomes a growing pause (10, 20, 30 min) and the crew tries again. If the LLM provider is down, every agent step falls back to its deterministic rule, so a model outage cannot end the night.
- Every step is checkpointed by Omega, and all crew facts live in `runs/<runId>/crew-state.json`, so a restarted controller continues without redoing finished work.

## The task the crew gets

Fine-tune `Qwen/Qwen3-4B-Instruct-2507` with QLoRA so a customer-support message comes back as JSON `{category, intent, reply}`. Data: the [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (CDLA-Sharing-1.0), downloaded by `npm run seed`.

### Planted traps (disclosed)

To make the night realistic, `traps/seed.py` and the handed-over config plant problems on purpose; the crew never reads them. Full list: [`traps/LEDGER.md`](traps/LEDGER.md). Malformed rows, schema drift, eval leakage, oversized examples, `bf16` on a T4, batch size 16, a high learning rate, and a checkpoint helper that sorts names as text.

## Results

| Run | Unattended | What happened |
|---|---|---|
| [`submission-night-9`](runs/submission-night-9/) | **6 h 19 min**, ended on its own with a report | Caught all 3 data traps. Trained to step 410 (loss 0.92 → 0.58). The free Colab GPU was lost 15 times; the crew opened new sessions, resumed from the step-360 checkpoint, paused and retried. 22 incidents, all handled. NVIDIA NIM failed 12 times; the fallback rules covered each. [Morning report](runs/submission-night-9/morning-report.md). |
| [`submission-night-5`](runs/archive/submission-night-5/) | 6 h 49 min | No free GPU all day (HTTP 503); the crew paused and retried. Ended on an LLM provider outage, which led to the model-fallback fix. |
| [`submission-night-2`](runs/submission-night-2/) | 3 h 24 min | **Full fine-tune, 740 steps, 2 epochs, eval loss 0.571.** Two OOM crashes fixed by the SRE (batch 16 → 4 → 1, sequence cap 1024 → 512). |
| [`night-2`](runs/night-2/) | — | Tirion wrote the trainer, then **repaired two real `transformers` API breaks** during the run (`warmup_ratio`, `evaluation_strategy`). |

Each run folder has `agent.log` (timestamped), `incidents.jsonl`, `crew-state.json`, Tirion briefs and transcripts in `tirion/`, and the morning report. Checkpoints (150 MB each) are not committed.

Honest limits: free Colab GPUs drop often and sometimes cannot be allocated for hours, so no single run both lasted 6+ hours and finished training. Evaluation in run 9 did not happen because no GPU could be allocated at the end.

## Run it

Requirements: Node.js 22.18+, Python 3, [Tirion](https://www.tirioncode.com/) signed in to a model provider, the [Omega CLI](https://docs.futureagi.com/docs/omega), the Colab CLI (`google-colab-cli`) signed in, and an NVIDIA NIM API key.

```bash
npm install
cp .env.example .env         # add NVIDIA_API_KEY
npm run doctor               # checks tools, keys and data
npm run seed                 # download the dataset and plant the traps
npm run night                # open Omega Studio (keeps the laptop awake)
bash scripts/start-night.sh my-night "My night" 4191   # start a run
```

Or start the run from Studio with input `{ "runId": "my-night" }`.

### Pull-the-plug test

1. Start a run and wait until training writes checkpoints.
2. Press `Ctrl+C` in the `npm run night` terminal.
3. Run `npm run night` again, open the run in Studio, click **Continue**.
4. Finished steps (intake, data gate, Tirion builds, preflight) are not repeated, and training resumes from the last synced checkpoint.

To lose the GPU instead: `npm run chaos -- stop-session`.

## Tools used

- **Tirion** (Sonar): headless Builder inside the workflow. Wrote `mission/work/*` (data gate, trainer, evaluator, heartbeat) from the mission spec and contract tests, and repaired the trainer during runs. Models: free Gemini Flash / Flash-Lite tiers, with automatic fallback when a daily quota runs out.
- **Omega** (Future AGI): workflow graph, durable checkpoints, Studio.
- **SonarQube Cloud**: quality gate on every push (`.github/workflows/sonar.yml`).
- **NVIDIA NIM**: model for the night lead, SRE and reporter agents.
- **Google Colab** (free T4): the GPU worker.
- **Other AI assistance**: the Omega orchestration code in `src/` was written with help from an AI coding assistant outside Tirion. Tirion wrote the training code that runs on the GPU and did every in-run repair.

## Layout

```
src/nightwatch/   Omega workflow, agents, tools, policy, Colab and Tirion adapters
mission/          what the crew receives: MISSION.md, config, contract tests; work/ is written by Tirion
traps/            sealed trap ledger and seeder
runs/             run evidence: logs, incidents, crew state, Tirion transcripts, morning reports
scripts/          Studio launcher (keeps the laptop awake), run starter, alarm
test/             recovery-policy tests
```
