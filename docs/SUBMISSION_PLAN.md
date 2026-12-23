# Night Shift submission plan: FineTune NightWatch

Deadline: **Wed Dec 23, 11:59 PM IST (18:29 UTC)**. Aim to submit on Dec 23 by noon IST.

The official 8-hour run `submission-night-3` started Sun Dec 20, 14:15 UTC (19:45 IST) and ends at 22:15 UTC (03:45 IST Monday).

---

## Phase 0: Tonight (Sun Dec 20). The official run

| Step | What | Why |
|---|---|---|
| 0.1 | Leave the `npm run night` terminal, the laptop and Wi-Fi alone until about 04:00 IST. Charger plugged in, sleep off. | The rules say "don't touch them for at least 6 hours in a row". Touching anything resets that. |
| 0.2 | Do nothing else in the project folder (no git, no edits). | Studio runs this code. An edit or a git checkout could change it mid-run. |
| 0.3 | In the morning, read `runs/submission-night-3/morning-report.md` and `agent.log`. | This is the 6-hour evidence and the morning-report bonus entry. |

Outcome: a timestamped log of 8 unattended hours, real checkpoints, incidents and recoveries, and a morning report.

---

## Phase 1: Mon Dec 21 morning. Check the night (30 min)

| Step | What | Why |
|---|---|---|
| 1.1 | Confirm the log spans at least 6 hours, from the first line to the last. | Hard requirement. |
| 1.2 | List what happened: data traps caught, OOM fixes, lost sessions, pauses, finished runs, eval scores. | This list becomes the story for the video and README. |
| 1.3 | If the run died before 6 hours, find the cause, fix it, and run again Monday night. | We have one spare night (Mon) before the deadline day. |

---

## Phase 2: Mon Dec 21. Repo and SonarQube (2-3 hours)

| Step | What | Who | Why |
|---|---|---|---|
| 2.1 | `git init`, check `.gitignore` (no `.env`, no `.omega/`, no checkpoints, no dataset). | Me | Keys must never be public. Checkpoints are 150 MB each. The dataset is downloaded by `npm run seed`. |
| 2.2 | Pick evidence to commit: `runs/submission-night-3/` logs, incidents, crew state, morning report, Tirion briefs and transcripts. Leave out the large `.tar` files. | Me | Judges need the 6-hour log in the repo's `runs/` folder. |
| 2.3 | First commit, push to a new **public** GitHub repo. | You (GitHub login) | Required: public repo started during the hackathon. |
| 2.4 | Sign in to sonarcloud.io with GitHub, import the repo, choose GitHub Actions, add the `SONAR_TOKEN` secret. | You | Needs your accounts. |
| 2.5 | Add `sonar-project.properties` and `.github/workflows/sonar.yml` (tests + coverage + scan on every push). | Me prepares, Tirion commits | SonarQube must check each push. |
| 2.6 | Push, read the first scan's issues. | You | We need real issues found and fixed in public view. |
| 2.7 | **Open Tirion Desktop in the project and have it fix the SonarQube issues**, one commit per fix, until the quality gate is green. Record your screen during part of this. | You + Tirion | Earns the Tirion + SonarQube points (25), and the video needs Tirion building. |
| 2.8 | Make sure the gate is green on `main`. | You | Hard requirement. |

---

## Phase 3: Mon Dec 21. Move up to "Best" on tools working together (2 hours)

| Step | What | Why |
|---|---|---|
| 3.1 | Add a SonarQube check to the repair step: after Tirion repairs code at night, run a local Sonar scan (or call the SonarQube Cloud API) and reject the repair if it adds new issues. | The judges' "Best" level: every code change goes to Tirion, and nothing counts until SonarQube passes it. This category is also the tie-break. |
| 3.2 | Add a step where the Omega crew reads open SonarQube issues at the start of the night and hands safe ones to Tirion. | The "Better" level: agents read SonarQube results and act on them. |
| 3.3 | Have Tirion build 3.1 and 3.2 from a written brief, and keep its session log. | Tirion has to be the main tool from here on. |
| 3.4 | Run the tests, push, and keep the gate green. | — |

If time is short, do 3.1 only.

---

## Phase 4: Mon Dec 21 evening. Pull-the-plug recording (1 hour)

| Step | What | Why |
|---|---|---|
| 4.1 | Start a short run `demo-plug-1` in Studio. Wait until training writes checkpoints (about 15 min). | We need a run that is mid-job. |
| 4.2 | Start the screen recorder. Show Studio with the run in "SRE watches training" and the latest checkpoint step. | Proof of where it was. |
| 4.3 | Press `Ctrl+C` in the `npm run night` terminal. Studio shows the run as interrupted. | This is "pulling the plug". |
| 4.4 | Run `npm run night` again, open the run, click **Continue**. | Omega resumes from its last saved step. |
| 4.5 | Show that finished steps (intake, data gate, Tirion builds, preflight) are **not** run again, and training resumes from the synced checkpoint. | The rules: "without redoing work they already finished". The judges may test this themselves. |
| 4.6 | Optionally run `npm run chaos -- stop-session` mid-training to show the crew handling a lost GPU. | Shows recovery on the GPU side too. |

---

## Phase 5: Tue Dec 22. README, video, posts (4-5 hours)

### 5.1 README (written with Tirion)

1. What it does in two sentences.
2. The chore: watching an overnight fine-tune and fixing what breaks.
3. Agent roles and the Omega graph (Studio screenshot).
4. How Tirion is used: builds the training code from contract tests and repairs it at night.
5. How SonarQube is used: quality gate on every push, and the repair check from Phase 3.
6. The planted traps, disclosed openly (link `traps/LEDGER.md`).
7. Results from the official night: hours, incidents, checkpoints, eval scores. Link to the run log and morning report.
8. Setup: Node 22.18+, Python 3, Tirion, Omega CLI, Colab CLI, `.env` from `.env.example`, `npm run seed`, `npm run night`.
9. Pull-the-plug instructions for judges.
10. **Tools used**: Tirion (Builder and night repairs), Omega, SonarQube Cloud, NVIDIA NIM, Colab. State plainly that the Omega orchestration code was written with help from another AI assistant, as the FAQ asks.
11. Known limits: free Colab GPUs drop, T4 speed, eval on a 60-row slice.

### 5.2 The 3-minute video

| Time | Show | Say (short) |
|---|---|---|
| 0:00-0:15 | Title, then a T4 training log | "Fine-tunes run all night and break while you sleep. NightWatch is a crew of agents that keeps them alive." |
| 0:15-0:45 | Tirion Desktop writing `train.py` from the brief and running the contract tests; a SonarQube issue being fixed | "Tirion builds the training code from a spec and tests, and fixes what SonarQube finds." |
| 0:45-1:20 | Omega Studio graph; walk the nodes; one night's incidents (OOM, then batch 16→4→1 and seq cap, data traps) | "Each agent has one job. The SRE reads the crash, picks an allowed fix, and the crew relaunches." |
| 1:20-1:50 | A Tirion night repair: crash log, Tirion session, tests pass, relaunch | "When the bug is in our code, the crew hands it to Tirion, and the fix only counts if tests and SonarQube pass." |
| 1:50-2:30 | Pull-the-plug recording from Phase 4 | "I kill the controller mid-training. On restart it continues from the saved step and doesn't redo finished work." |
| 2:30-2:55 | Morning report: bottom line, what went wrong, needs you | "In the morning: what it did, what broke, and what needs a human. Honest, including the failures." |
| 2:55-3:00 | Repo link, SonarQube badge | — |

Tips: record each part separately and cut them together. Speed up long waits. Keep it under 3:00.

### 5.3 Social posts (bonus prize)

One post on X and one on LinkedIn, saying it's for the Night Shift hackathon and tagging @SonarSource, @FutureAGI_ and @WeMakeDevs (Sonar, Future AGI and WeMakeDevs on LinkedIn). A 30-second clip of the pull-the-plug test works well.

---

## Phase 6: Wed Dec 23. Submit (1 hour, finish by noon IST)

| Step | What |
|---|---|
| 6.1 | Star github.com/future-agi/omega (HomeView draw). |
| 6.2 | Fill in the Tirion + Omega feedback form: what worked, what broke, what's missing. We have real notes: Gemini free-tier quota, Gemma's 16k tokens-per-minute limit, Studio reload killing runs, the tool-journal warning, Colab session loss. |
| 6.3 | On the WeMakeDevs project page, submit: repo URL, SonarQube project URL, link to the run log in `runs/`, video link, feedback form confirmation, X and LinkedIn links. |
| 6.4 | Check that the repo is public, the gate is green, and the video plays while logged out. |

---

## Checklist

- [ ] 6+ hour unattended log in `runs/`
- [ ] Morning report
- [ ] Public GitHub repo, started during the hackathon
- [ ] README with setup, agents, tools disclosure, traps disclosure
- [ ] SonarQube Cloud connected, gate green on `main`
- [ ] Tirion visibly fixing SonarQube issues (commits + recording)
- [ ] SonarQube check in the night repair step ("Best")
- [ ] Pull-the-plug recorded
- [ ] Video ≤ 3:00
- [ ] Feedback form
- [ ] Omega starred, X + LinkedIn posts
- [ ] Submitted on the WeMakeDevs page
