import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, relative } from "node:path";
import { ensureDir, truncateTail } from "../util/fs.ts";
import { runProcess, sleep } from "./shell.ts";
import { MISSION_DIR, PROJECT_ROOT, runDir, settings } from "./settings.ts";
import { log, saveState, type CrewState } from "./state.ts";

/** Folders Tirion may never change. A change there is reverted and the call is rejected. */
const PROTECTED = [join(MISSION_DIR, "tests"), join(MISSION_DIR, "data"), join(MISSION_DIR, "config"), join(MISSION_DIR, "MISSION.md"), join(PROJECT_ROOT, "traps"), join(PROJECT_ROOT, "src")];

function walk(path: string, out: string[]): void {
  if (!existsSync(path)) return;
  const info = statSync(path);
  if (info.isFile()) {
    out.push(path);
    return;
  }
  for (const name of readdirSync(path)) {
    if (name === "node_modules" || name === "__pycache__" || name === "clean") continue;
    walk(join(path, name), out);
  }
}

export type Snapshot = Map<string, { hash: string; bytes: Buffer }>;

function snapshot(paths: readonly string[]): Snapshot {
  const files: string[] = [];
  for (const path of paths) walk(path, files);
  const result: Snapshot = new Map();
  for (const file of files) {
    const bytes = readFileSync(file);
    result.set(file, { hash: createHash("sha256").update(bytes).digest("hex"), bytes });
  }
  return result;
}

function diff(before: Snapshot, after: Snapshot): string[] {
  const changed = new Set<string>();
  for (const [file, entry] of after) if (before.get(file)?.hash !== entry.hash) changed.add(file);
  for (const file of before.keys()) if (!after.has(file)) changed.add(file);
  return [...changed].map((file) => relative(PROJECT_ROOT, file)).sort((a, b) => a.localeCompare(b));
}

function restore(before: Snapshot, after: Snapshot): void {
  for (const [file, entry] of before) if (after.get(file)?.hash !== entry.hash) writeFileSync(file, entry.bytes);
}

const CODE_DIRS = [join(MISSION_DIR, "work"), join(MISSION_DIR, "lib")];

/** Remember the crew's code before a repair, so a repair that breaks the tests can be rolled back. */
export function snapshotCode(): Snapshot {
  return snapshot(CODE_DIRS);
}

/** Put the code back as it was in `before`. Files the repair added are left in place but reported. */
export function restoreCode(before: Snapshot): string[] {
  const after = snapshot(CODE_DIRS);
  restore(before, after);
  return [...after.keys()].filter((file) => !before.has(file)).map((file) => relative(PROJECT_ROOT, file));
}

export interface TirionResult {
  ok: boolean;
  sessionId: string;
  exitCode: number;
  durationSec: number;
  changedFiles: string[];
  rejected?: string;
  answer: string;
  transcript: string;
}

/** Read Tirion's JSONL stream: session id, answer text, outcome, tool calls and cost. */
function parseStream(stdout: string): { sessionId?: string; answer: string; outcome?: string; tools: string[]; usdMicros: number } {
  let sessionId: string | undefined;
  let outcome: string | undefined;
  let answer = "";
  let usdMicros = 0;
  const tools: string[] = [];
  for (const line of stdout.split("\n")) {
    if (!line.startsWith("{")) continue;
    let event: { type?: string; data?: unknown };
    try {
      event = JSON.parse(line) as { type?: string; data?: unknown };
    } catch {
      continue;
    }
    const data = event.data as Record<string, unknown> | string | undefined;
    if (event.type === "stream_header" && data && typeof data === "object") sessionId = String(data.session_id ?? "");
    else if (event.type === "text_delta" && typeof data === "string") answer += data;
    else if (event.type === "tool_call_started" && data && typeof data === "object") tools.push(String(data.name ?? "?"));
    else if (event.type === "completed" && data && typeof data === "object") {
      const cost = data.cost as Record<string, unknown> | undefined;
      usdMicros += Number(cost?.estimated_usd_micros ?? 0);
    } else if (event.type === "run_outcome" && data && typeof data === "object") {
      outcome = String((data.outcome as Record<string, unknown> | undefined)?.status ?? "");
    }
  }
  return { ...(sessionId ? { sessionId } : {}), answer: truncateTail(answer.trim(), 3000), ...(outcome ? { outcome } : {}), tools, usdMicros };
}

/**
 * Hand one coding task to Tirion, headless. The brief is the whole prompt. Tirion runs in the mission
 * folder with workspace access, no subagents, a wall-clock limit, and no network (allow-and-record refuses
 * network asks unless --allow-network is passed). Edits to protected files are reverted.
 */
export async function runTirion(state: CrewState, task: string, brief: string): Promise<TirionResult> {
  if (state.tirionCalls >= settings.maxTirionCalls) {
    return { ok: false, sessionId: "", exitCode: -1, durationSec: 0, changedFiles: [], rejected: "Tirion call budget spent", answer: "", transcript: "" };
  }
  state.tirionCalls += 1;
  saveState(state);

  const seq = String(state.tirionCalls).padStart(2, "0");
  const label = `${seq}-${task}`;
  const dir = join(runDir(state.runId), "tirion");
  ensureDir(dir);
  const briefPath = join(dir, `${label}.brief.md`);
  writeFileSync(briefPath, brief);

  const protectedBefore = snapshot(PROTECTED);
  const workBefore = snapshot([join(MISSION_DIR, "work"), join(MISSION_DIR, "lib")]);
  const exhausted = (state.exhaustedModels ??= []);

  let result: Awaited<ReturnType<typeof runProcess>> = { code: 1, stdout: "", stderr: "no Tirion model left with free quota today", durationMs: 0, timedOut: false };
  let stream: ReturnType<typeof parseStream> = { answer: "", tools: [], usdMicros: 0 };
  let model = "";
  let transcript = "";
  let quotaWaits = 0;
  const models = settings.tirionModels.filter((m) => !exhausted.includes(m));
  for (let index = 0; index < models.length; ) {
    model = models[index];
    log(state.runId, "tirion.started", { task, label, model: `${settings.tirionProvider}/${model}` });
    result = await runProcess(settings.tirionBin, [
      "--prompt", `@${briefPath}`,
      "--format", "jsonl",
      "--access", "workspace",
      "--no-subagents",
      "--prompt-permission-mode", "allow-and-record",
      "--timeout", String(settings.tirionTimeoutSec),
      "--build-provider-profile", settings.tirionProvider,
      "--build-base-model", model,
      "-C", MISSION_DIR
    ], { cwd: MISSION_DIR, timeoutMs: (settings.tirionTimeoutSec + 60) * 1000 });
    stream = parseStream(result.stdout);
    transcript += `\n=== model ${model} ===\n${result.stdout}\n--- stderr ---\n${result.stderr}`;
    const quota = /RESOURCE_EXHAUSTED|Quota exceeded/i.test(result.stderr);
    if (stream.outcome === "completed" || !quota) break;
    // Free-tier quota: a per-minute limit clears after a short wait; a per-day limit does not.
    const perMinute = /per minute/i.test(result.stderr) && !/per day/i.test(result.stderr) && !/waiting cannot clear it/i.test(result.stderr);
    if (perMinute && quotaWaits < 2) {
      quotaWaits += 1;
      log(state.runId, "tirion.quota_wait", { model, waitSec: 65 });
      await sleep(65_000);
      continue;
    }
    exhausted.push(model);
    saveState(state);
    log(state.runId, "tirion.model_exhausted", { model, next: models[index + 1] ?? null });
    quotaWaits = 0;
    index += 1;
  }

  const transcriptPath = join(dir, `${label}.jsonl`);
  writeFileSync(transcriptPath, transcript);
  const sessionId = stream.sessionId ?? label;

  const protectedAfter = snapshot(PROTECTED);
  const touchedProtected = diff(protectedBefore, protectedAfter);
  let rejected: string | undefined;
  if (touchedProtected.length > 0) {
    restore(protectedBefore, protectedAfter);
    rejected = `edited protected files, reverted: ${touchedProtected.join(", ")}`;
  }
  const changedFiles = diff(workBefore, snapshot([join(MISSION_DIR, "work"), join(MISSION_DIR, "lib")]));
  const ok = result.code === 0 && !result.timedOut && !rejected && stream.outcome === "completed";
  const out: TirionResult = {
    ok,
    sessionId,
    exitCode: result.code,
    durationSec: Math.round(result.durationMs / 1000),
    changedFiles,
    ...(rejected ? { rejected } : {}),
    answer: stream.answer || truncateTail(result.stderr, 1500),
    transcript: relative(PROJECT_ROOT, transcriptPath)
  };
  log(state.runId, ok ? "tirion.finished" : "tirion.failed", {
    task, sessionId, model, exitCode: result.code, outcome: stream.outcome, timedOut: result.timedOut, durationSec: out.durationSec,
    toolCalls: stream.tools.length, costUsd: Number((stream.usdMicros / 1e6).toFixed(4)), changedFiles, rejected
  });
  return out;
}
