// The crew must not end the night early: "stop" before morning becomes a pause; "finish" at morning ends it.
import { test } from "node:test";
import assert from "node:assert/strict";
import { rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { recoveryAct } from "../src/nightwatch/tools.ts";
import { runDir } from "../src/nightwatch/settings.ts";
import { loadState, saveState } from "../src/nightwatch/state.ts";

const RUN = "test-recovery-policy";

function setup(status: string, signature: string): void {
  rmSync(runDir(RUN), { recursive: true, force: true });
  const state = loadState(RUN);
  state.attempts.push({ n: 1, startedAt: new Date().toISOString(), outputDir: "/content/run/out-1", resumeFrom: "none", config: { ...state.config }, purpose: "test" });
  state.eventSeq += 1;
  saveState(state);
  const report = { eventId: `ev-${state.eventSeq}-${status}`, status, signature, attempt: 1, step: 0, checkpoints: [], evals: [], logTail: "", evidence: "" };
  writeFileSync(join(runDir(RUN), "last-watch.json"), JSON.stringify(report));
}

const call = (decision: object) => recoveryAct.execute({ runId: RUN, decision: JSON.stringify(decision) }, {} as never) as Promise<Record<string, unknown>>;

test("stop before morning becomes a cooldown, not the end of the night", async () => {
  setup("crashed", "unknown");
  const out = await call({ action: "stop", changes: {}, reason: "giving up", repairHint: "" });
  assert.equal(out.action, "cooldown");
  assert.equal(out.done, false);
  const state = loadState(RUN);
  assert.equal(state.finished, false);
  assert.ok(state.cooldownUntil && new Date(state.cooldownUntil).getTime() > Date.now());
});

test("pauses grow: 10 then 20 minutes", async () => {
  setup("stalled", "no_heartbeat");
  const first = await call({ action: "stop", changes: {}, reason: "a", repairHint: "" });
  assert.equal(first.cooldownMin, 10);
  const state = loadState(RUN);
  writeFileSync(join(runDir(RUN), "last-watch.json"), JSON.stringify({ eventId: "ev-second", status: "stalled", signature: "no_heartbeat", attempt: 1, step: 0, checkpoints: [], evals: [], logTail: "", evidence: "" }));
  saveState(state);
  const second = await call({ action: "stop", changes: {}, reason: "b", repairHint: "" });
  assert.equal(second.cooldownMin, 20);
});

test("morning ends the night", async () => {
  setup("budget_exhausted", "deadline");
  const out = await call({ action: "finish", changes: {}, reason: "morning", repairHint: "" });
  assert.equal(out.done, true);
  assert.equal(loadState(RUN).finished, true);
  rmSync(runDir(RUN), { recursive: true, force: true });
});
