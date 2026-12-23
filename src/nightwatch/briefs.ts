import { readFileSync } from "node:fs";
import { join } from "node:path";
import { MISSION_DIR } from "./settings.ts";

const RULES = `## Rules for this task

- Work only inside the mission folder you were started in.
- You may create or edit files in \`work/\`. Do not edit \`tests/\`, \`data/\`, \`config/\`, \`MISSION.md\` or anything outside the mission folder. Edits there are reverted and your work is rejected.
- No network access. Do not install packages. The laptop has Python 3 with the standard library only, so the contract tests must pass without torch.
- Heavy imports (torch, transformers, peft, bitsandbytes, datasets) go inside functions, never at module top level.
- When you finish, run the contract tests named below and report the result in one short paragraph.`;

function mission(): string {
  return readFileSync(join(MISSION_DIR, "MISSION.md"), "utf8");
}

export function buildBrief(stage: "data_gate" | "trainer", notes: string, lastFailure?: string): string {
  const goal =
    stage === "data_gate"
      ? `## Your task: write work/data_gate.py

Write \`work/data_gate.py\` exactly as MISSION.md describes. It must:
- read \`--raw\` line by line and survive lines that are not valid JSON;
- accept rows with \`instruction\`/\`response\` and normalize rows that use \`prompt\`/\`completion\` instead;
- quarantine rows with a missing or blank \`instruction\` or \`response\`, a missing \`category\` or \`intent\`, or invalid JSON, with the reason;
- drop exact duplicate rows (same instruction and response) and any row whose instruction also appears in \`--eval\`;
- write \`train.jsonl\`, \`quarantine.jsonl\` and \`report.json\` with the counts \`total\`, \`kept\`, \`quarantined\`, \`normalized\`, \`duplicates\`, \`leaked\`, plus the longest kept row in characters.

Contract tests: \`python3 -m unittest -v tests.test_data_gate\``
      : `## Your task: write work/heartbeat.py, work/train.py and work/evaluate.py

Write the three files exactly as MISSION.md describes. Requirements beyond the mission text:
- \`train.py\` reads every key of \`config/train.json\` and passes it to the trainer. \`max_seq_len: null\` means no truncation.
- Train on chat-formatted examples: the user turn is the customer message; the assistant turn is the JSON object built from the row's \`category\`, \`intent\` and \`response\` (as \`reply\`). Compute the loss on the assistant turn only.
- Evaluate on \`--eval\` every \`eval_steps\`, save every \`save_steps\`, and keep \`load_best_model_at_end\` off so checkpoints stay as saved.
- \`--resume-from auto\` resolves the checkpoint with \`lib.ckpt.latest_checkpoint(output_dir)\`; \`none\` starts fresh; any other value is a checkpoint path.
- Call \`write_heartbeat\` at every logging step with \`step\`, \`loss\`, \`learning_rate\`, \`epoch\` and \`gpu_mem_gb\`.
- \`evaluate.py --checkpoint\` loads the base model in 4-bit plus the adapter, generates greedily (max 256 new tokens) for each eval row, writes one JSON line per row with \`instruction\` and \`output\`, then scores. Offline scoring strips a \`\`\`json fence before parsing.

Contract tests: \`python3 -m unittest -v tests.test_trainer\``;

  return [
    "You are the Builder on an overnight fine-tuning crew. Nobody is awake to answer questions; make sensible choices and state them.",
    goal,
    RULES,
    notes ? `## Notes from the night lead\n\n${notes}` : "",
    lastFailure ? `## Your previous attempt failed these contract tests\n\nFix the code so they pass.\n\n\`\`\`\n${lastFailure}\n\`\`\`` : "",
    `## MISSION.md\n\n${mission()}`
  ].filter(Boolean).join("\n\n");
}

export function repairBrief(input: { status: string; signature: string; location?: string; hint: string; logTail: string; evidence: string }): string {
  return [
    "You are the Builder on an overnight fine-tuning crew. Training on the GPU hit a problem that looks like a code defect. Fix the root cause with the smallest correct change.",
    `## What the SRE saw

- status: ${input.status}
- failure signature: ${input.signature}${input.location ? `\n- last frame in our code: ${input.location}` : ""}
- SRE hint: ${input.hint}

${input.evidence}

Last lines of the training log:

\`\`\`
${input.logTail}
\`\`\``,
    `## Rules for this task

- You may edit files in \`work/\` and \`lib/\`. Do not edit \`tests/\`, \`data/\`, \`config/\` or \`MISSION.md\`.
- If you fix a bug in \`lib/\`, add a regression test for it in a new file \`work/test_regression.py\` (unittest, standard library only) and run it.
- No network access, no package installs.
- When you finish, run \`python3 -m unittest -v tests.test_trainer\` and your regression test, and report in one short paragraph what the bug was and what you changed.`,
    `## MISSION.md\n\n${mission()}`
  ].join("\n\n");
}
