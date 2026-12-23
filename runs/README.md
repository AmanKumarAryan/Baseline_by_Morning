# Run evidence

**Start here: [`submission-night-9/`](submission-night-9/) is the official 6-hour run.**

| Folder | What it shows |
|---|---|
| [`submission-night-9/`](submission-night-9/) | **Official submission run.** 6 h 19 min unattended (2026-12-22 14:08 → 20:27 UTC), ended on its own with a [morning report](submission-night-9/morning-report.md). 22 incidents handled, including 15 lost Colab GPU sessions and a resume from the step-360 checkpoint. |
| [`submission-night-2/`](submission-night-2/) | The complete fine-tune: 740 steps, 2 epochs, eval loss 0.571, after the crew fixed two out-of-memory crashes. |
| [`night-2/`](night-2/) | Tirion writing the training code, then repairing two `transformers` API breaks during the run (`tirion/04-repair.*`, `tirion/05-repair.*`). |
| [`sonar-fixes/`](sonar-fixes/) | Tirion fixing the 10 issues SonarQube Cloud found (briefs in `docs/briefs/`). |
| [`archive/`](archive/) | Earlier runs while the workflow was being hardened. Each one stopped for a reason that led to a fix: laptop suspend, Omega's 64-step limit, LLM provider outages, a flat battery. Kept for honesty, not needed to judge. |

Each run folder has `agent.log` (timestamped), `agent.log.jsonl`, `incidents.jsonl`, `crew-state.json` and, when it got that far, `morning-report.md` and Tirion's briefs and transcripts in `tirion/`.
