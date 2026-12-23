# Demo video script (3:00 max)

## What the judges require in the video

1. Tirion building the project
2. The agents at work (Omega)
3. The pull-the-plug test: stop the program in the middle of a job, start it again, and it continues from where it stopped without redoing finished work
4. 3 minutes or less, clear

Also worth showing for points: SonarQube gate passing and Tirion fixing SonarQube issues (25 pts), the morning report (bonus prize).

## Record these clips first (raw, any length; you cut them later)

| Clip | What to capture | Where |
|---|---|---|
| A | Pull-the-plug test (steps below) | terminal + Studio |
| B | Studio graph: scroll the whole workflow, click a finished run, open "SRE decides" and "Recovery acts" steps | Studio, run `submission-night-9` |
| C | Tirion sessions: `tirion sessions list --all-workspaces`, then `tirion sessions show <id>` of a repair | terminal or Tirion Desktop |
| D | Tirion's code: `mission/work/train.py` and a Tirion transcript in `runs/night-2/tirion/` | editor |
| E | SonarQube: Activity page (failed → passed), the issues Tirion fixed, gate Passed | sonarcloud.io |
| F | GitHub commits "Fix 8 SonarQube issues (by Tirion)" and "Fix the 2 remaining..." | github.com |
| G | Night log: `runs/submission-night-9/agent.log` scrolled; `incidents.jsonl` | editor |
| H | Morning report: `runs/submission-night-9/morning-report.md` rendered | GitHub or editor preview |

## Clip A: pull-the-plug test, step by step

"Pull the plug" = kill the program while it is working, as if the laptop crashed, then start it again and show it picks up where it stopped.

1. Start screen recording. Terminal 1: `cd ~/Documents/Hackathon/baseline-by-morning && npm run night`
2. In the Studio tab, open the nightwatch entry, input `{ "runId": "demo-plug" }`, click **Send** once.
3. Wait until the left list shows several green steps (Mission intake, Night lead, Tirion steps, Data gatekeeper...) and the current step is **GPU preflight**, **Launch** or **SRE watches training**. Say: "it's in the middle of the job."
4. Optional, terminal 2: `tail -f runs/demo-plug/agent.log` so viewers see the log moving.
5. **Pull the plug:** click terminal 1 and press **Ctrl+C**. Studio stops. Say: "I just killed it."
6. Run `npm run night` again in terminal 1. Refresh Studio. The run shows **Interrupted**. Click **Continue**.
7. Show: the green steps stay green and are not run again; the run carries on from the step it was on. In terminal 2 the log continues; it says `night.reopened` and does not redo the data gate or the Tirion builds.
8. Stop recording. Leave it running or press Ctrl+C when done.

If Colab gives no GPU right now, that is fine: the crew logs the GPU outage and pauses, and that pause is the job you interrupt. If a GPU is available, interrupt while it says `SRE watches training` and show it resuming training from the checkpoint.

## Final cut (about 2:55)

| Time | Show (clips) | Say |
|---|---|---|
| 0:00–0:12 | Title card, then G (log scrolling) | "Fine-tunes run all night and break while you sleep. FineTune NightWatch is an Omega agent crew that babysits the run, fixes what breaks, and hands you a report in the morning." |
| 0:12–0:40 | B (Studio graph, scroll top to bottom) | "One Omega workflow. A night lead plans. Tirion writes the training code. A data gatekeeper cleans the data. Then a loop: the SRE watches the GPU, an agent picks a fix from an allowlist, and the recovery engineer applies it." |
| 0:40–1:10 | D + C (Tirion code, Tirion sessions) | "Tirion is the builder inside the workflow. It wrote the data gate, trainer and evaluator from a spec and contract tests. During a run, transformers rejected two arguments; the crew handed the crash to Tirion, Tirion fixed it, tests passed, training relaunched." |
| 1:10–1:35 | G (incidents) | "We planted traps: bad rows, eval leakage, bf16 on a T4, a batch too big. The crew caught the data traps, and fixed two out-of-memory crashes by cutting batch size and capping sequence length. The free GPU dropped 15 times in one night; each time it got a new session and resumed from a checkpoint." |
| 1:35–2:15 | A (pull-the-plug, sped up) | "Now I kill the controller in the middle of the job. Start it again, click Continue. Finished steps are not run again; it continues from where it stopped." |
| 2:15–2:35 | E + F (SonarQube, commits) | "Every push is checked by SonarQube. It found 10 issues; Tirion fixed all of them, and the quality gate passes." |
| 2:35–2:55 | H (morning report) | "In the morning: what it did, what broke, and what needs you. 6 hours 19 minutes unattended, 22 incidents handled, and it admits what didn't work." |
| 2:55–3:00 | Repo URL | github.com/AmanKumarAryan/Baseline_by_Morning |

## Tips

- Record at 1080p. Zoom the terminal font so text is readable.
- Speed up waits (2x–8x). Cut dead time.
- Keep it under 3:00; judges check.
- Upload to YouTube as Unlisted, check it plays logged out.
