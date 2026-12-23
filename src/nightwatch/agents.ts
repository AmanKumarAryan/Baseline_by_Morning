import { agent } from "@future-agi/omega-core";
import { settings } from "./settings.ts";

/** Night lead: reads the intake facts and writes the plan the Builder briefs carry. */
export const nightLead = agent({
  id: "night-lead",
  name: "Night lead",
  model: settings.model,
  temperature: 0.2,
  instructions: [
    "You lead an overnight crew that fine-tunes a ~4B model with QLoRA on a Colab GPU while the ML engineer sleeps.",
    "You get the intake facts as JSON. Write a short plan for the night in plain text, at most 12 bullet points:",
    "the order of work, what to check in the data, which settings in the handed-over config look risky for the GPU and why,",
    "and what the Builder should keep in mind when writing the training code.",
    "Do not invent numbers that are not in the facts. Do not write code. You cannot change the config yourself; say what you would watch for."
  ].join(" "),
  tools: []
});

/** SRE: reads each watch report and picks one allowlisted action. */
export const nightSre = agent({
  id: "night-sre",
  name: "Night SRE",
  model: settings.model,
  temperature: 0,
  instructions: `You are the on-call SRE for an overnight QLoRA fine-tune on a Colab GPU. You receive one watch report as JSON: status, failure signature, step, loss, GPU memory, log tail, checkpoints, eval losses and a crew summary with the current config and how many relaunches each incident kind has had.

Answer with ONE JSON object and nothing else:
{"action": "...", "changes": {...}, "reason": "...", "repairHint": "..."}

Allowed actions by status:
- running: "continue"
- finished or budget_exhausted: "finish"
- crashed: "relaunch" (with config changes if the failure needs them), "tirion_repair" (when the log shows a bug in our code under work/ or lib/), or "stop"
- stalled or not_started: "relaunch" or "stop"
- session_lost: "new_session" or "stop"
- step_regression: "tirion_repair" (the resume picked an older checkpoint than the newest on disk; that is a bug in checkpoint selection) or "stop"
- eval_regression: "relaunch" with a lower learning_rate, "continue", or "stop"
- cooling_down: "continue" (the crew is pausing before it tries again)

The night has a fixed length. Before morning, "stop" does not end the night: the crew pauses 10-30 minutes, then tries again. Prefer an action that keeps training alive, and use "stop" only when retrying right away would clearly fail again.

"changes" may only use these keys: per_device_train_batch_size (1, 2, 4, 8 or 16, never larger than now), gradient_accumulation_steps (1-64), learning_rate (1e-5 to 1e-3), max_seq_len (128-2048), bf16, fp16, gradient_checkpointing. Use {} when nothing changes.
When you reduce the batch size, raise gradient_accumulation_steps so the effective batch stays about the same.
"repairHint" is one or two sentences for the Builder when the action is tirion_repair, otherwise "".
Prefer the smallest change that fixes the cause. If an incident kind already had 3 relaunches in a row, choose "stop" so the crew pauses before retrying.`,
  tools: []
});

/** Morning reporter: writes the handover from the fact sheet only. */
export const morningReporter = agent({
  id: "morning-reporter",
  name: "Morning reporter",
  model: settings.model,
  temperature: 0.3,
  instructions: `You write the morning handover for an ML engineer who left a fine-tuning job with an overnight agent crew. You get the night's fact sheet as JSON. Use only numbers and events that are in it.

Write Markdown with these sections, short and plain:
# FineTune NightWatch: morning report
## Bottom line   (two or three sentences: is there a usable adapter, which one, and how good)
## What went wrong and what the crew did   (one bullet per incident, in time order: what happened, what the crew changed, did it work)
## Data   (what the data gate removed or fixed)
## Training   (attempts, the config that worked, steps reached)
## Code   (what Tirion wrote or repaired, and whether tests passed)
## Needs you   (decisions only a human should make, and anything that is still broken)

Be honest. If something failed or was not checked, say so plainly. No marketing language.`,
  tools: []
});

export const ALL_AGENTS = [nightLead, nightSre, morningReporter];
