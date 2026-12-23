import { existsSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, join, relative } from "node:path";
import { tool, type JsonObject, type JsonValue } from "@future-agi/omega-core";
import { ensureDir, truncateTail, writeJsonAtomic } from "../util/fs.ts";
import { buildBrief, repairBrief } from "./briefs.ts";
import { ColabError, createSession, download, execPython, listRemote, readRemoteFile, sessionAlive, sessionExists, upload } from "./colab.ts";
import { classifyFailure, validateDecision, type Decision, type WatchStatus } from "./policy.ts";
import { EVALUATE, LAUNCH, PACK, PREFLIGHT, PROBE } from "./remote.ts";
import { MISSION_DIR, PROJECT_ROOT, runDir, settings } from "./settings.ts";
import { runProcess, sleep } from "./shell.ts";
import {
  crewSummary, currentAttempt, hoursLeft, loadState, log, minutesSinceActive, recordIncident, saveState,
  type Attempt, type CrewState
} from "./state.ts";
import { restoreCode, runTirion, snapshotCode } from "./tirion.ts";

type Stage = "data_gate" | "trainer";
const STAGES: readonly Stage[] = ["data_gate", "trainer"];
const RUN_ID = { runId: { type: "string", minLength: 1, maxLength: 1024 } };

/** Studio may pass its JSON input through a text template as a string. Unwrap it once, then enforce the real run-ID contract. */
export function cleanRunId(value: unknown): string {
  let candidate = String(value ?? "").trim();
  if (candidate.startsWith("{") && candidate.endsWith("}")) {
    try {
      const parsed = JSON.parse(candidate) as { runId?: unknown };
      if (typeof parsed.runId === "string") candidate = parsed.runId.trim();
    } catch {
      // The validation below returns the useful error.
    }
  }
  if (!/^[A-Za-z0-9._-]+$/.test(candidate)) throw new Error(`runId must match ^[A-Za-z0-9._-]+$, got ${JSON.stringify(candidate)}`);
  return candidate;
}

function asStage(value: unknown): Stage {
  if (value === "data_gate" || value === "trainer") return value;
  throw new Error(`unknown build stage ${String(value)}`);
}

function skipped(state: CrewState, step: string): Record<string, unknown> | undefined {
  if (!state.blocked) return undefined;
  log(state.runId, `${step}.skipped`, { reason: state.blocked });
  return { skipped: true, reason: state.blocked };
}

// ---------------------------------------------------------------- local helpers

async function contractTests(stage: Stage): Promise<{ passed: boolean; output: string }> {
  const result = await runProcess(settings.python, ["-m", "unittest", "-v", `tests.test_${stage}`], { cwd: MISSION_DIR, timeoutMs: 5 * 60_000 });
  return { passed: result.code === 0, output: truncateTail(`${result.stderr}\n${result.stdout}`.trim(), 4000) };
}

async function missionTarball(runId: string): Promise<string> {
  const file = join(runDir(runId), "mission.tar.gz");
  const result = await runProcess("tar", [
    "-czf", file, "-C", PROJECT_ROOT,
    "--exclude=__pycache__", "--exclude=mission/data/raw_train.jsonl", "--exclude=mission/data/clean/quarantine.jsonl",
    "mission"
  ], { timeoutMs: 120_000 });
  if (result.code !== 0) throw new Error(`could not pack mission/: ${result.stderr}`);
  return file;
}

/** Make sure a GPU session exists and holds the current mission code. */
async function prepareSession(state: CrewState): Promise<Record<string, unknown>> {
  if (!(await sessionExists())) {
    log(state.runId, "colab.new_session", { session: settings.colabSession, gpu: settings.gpu });
    const created = await createSession();
    if (created.code !== 0) {
      return { ready: false, error: truncateTail(`${created.stdout}\n${created.stderr}`, 1500) };
    }
  }
  const tarball = await missionTarball(state.runId);
  await upload(tarball, "/content/mission.tar.gz");
  const pre = await execPython(PREFLIGHT, { NW_TARBALL: "/content/mission.tar.gz" }, 1800);
  const ready = pre.probe_exit === 0 && pre.cuda === true;
  if (ready) {
    state.session = { name: settings.colabSession, gpu: String(pre.gpu), vramGb: Number(pre.vram_gb), bf16: pre.bf16 === true, readyAt: new Date().toISOString() };
    saveState(state);
  }
  log(state.runId, "colab.preflight", { ready, gpu: pre.gpu, vramGb: pre.vram_gb, bf16: pre.bf16, diskFreeGb: pre.disk_free_gb });
  return { ready, ...pre };
}

function remoteOutputDir(n: number): string {
  return `/content/run/out-${n}`;
}

async function launch(state: CrewState, attempt: Attempt, restoreTar?: string): Promise<Record<string, unknown>> {
  const env: Record<string, string> = {
    NW_ATTEMPT: String(attempt.n),
    NW_OUTPUT_DIR: attempt.outputDir,
    NW_RESUME: attempt.resumeFrom,
    NW_CONFIG_JSON: JSON.stringify(attempt.config)
  };
  if (restoreTar) env.NW_RESTORE_TAR = restoreTar;
  // Stall detection counts from the latest launch, not from when the attempt record was created.
  attempt.startedAt = new Date().toISOString();
  saveState(state);
  const result = await execPython(LAUNCH, env, 120);
  log(state.runId, "training.launched", { attempt: attempt.n, purpose: attempt.purpose, resumeFrom: attempt.resumeFrom, outputDir: attempt.outputDir, ...result });
  return result;
}

function newAttempt(state: CrewState, purpose: string, options: { sameDir: boolean; resumeFrom: string; expectedStep?: number }): Attempt {
  const previous = currentAttempt(state);
  if (previous && !previous.endedAt) {
    previous.endedAt = new Date().toISOString();
    previous.outcome = previous.outcome ?? "replaced";
  }
  const n = state.attempts.length + 1;
  const attempt: Attempt = {
    n,
    startedAt: new Date().toISOString(),
    outputDir: options.sameDir && previous ? previous.outputDir : remoteOutputDir(n),
    resumeFrom: options.resumeFrom,
    config: { ...state.config },
    purpose,
    ...(options.expectedStep !== undefined ? { expectedStep: options.expectedStep } : {})
  } as Attempt;
  state.attempts.push(attempt);
  saveState(state);
  return attempt;
}

/** Copy the newest checkpoint of the attempt to the laptop, so a lost session costs at most one sync. */
async function syncLatest(state: CrewState, attempt: Attempt, checkpoints: Array<{ name: string; step: number }>): Promise<void> {
  const latest = checkpoints.at(-1);
  if (!latest) return;
  const already = state.synced.find((c) => c.attempt === attempt.n && c.step >= latest.step);
  if (already) return;
  const lastForAttempt = state.synced.filter((c) => c.attempt === attempt.n).at(-1);
  if (lastForAttempt && latest.step - lastForAttempt.step < 25) return;
  try {
    const packPath = `/content/sync/a${attempt.n}-${latest.name}.tar`;
    await execPython(PACK, { NW_CKPT_PATH: `${attempt.outputDir}/${latest.name}`, NW_PACK_PATH: packPath }, 900);
    const localDir = join(runDir(state.runId), "checkpoints");
    ensureDir(localDir);
    const localPath = join(localDir, basename(packPath));
    await download(packPath, localPath);
    state.synced.push({ attempt: attempt.n, name: latest.name, step: latest.step, localPath: relative(PROJECT_ROOT, localPath) });
    // keep the newest two copies on disk
    for (const old of state.synced.slice(0, -2)) {
      const path = join(PROJECT_ROOT, old.localPath);
      if (existsSync(path)) rmSync(path);
    }
    saveState(state);
    log(state.runId, "checkpoint.synced", { attempt: attempt.n, checkpoint: latest.name, sizeMb: Math.round(statSync(localPath).size / 1e6) });
  } catch (error) {
    log(state.runId, "checkpoint.sync_failed", { attempt: attempt.n, checkpoint: latest.name, error: (error as Error).message.slice(0, 300) });
  }
}

interface Probe {
  attempt: string;
  alive: boolean;
  exit_code: number | null;
  heartbeat: { step?: number; loss?: number; [key: string]: unknown } | null;
  heartbeat_age_sec?: number;
  log_tail: string;
  checkpoints: Array<{ name: string; step: number }>;
  evals: Array<{ step: number; eval_loss: number }>;
  gpu?: { mem_used_mb: number; mem_total_mb: number; util_pct: number };
}

interface WatchReport {
  eventId: string;
  status: WatchStatus;
  signature: string;
  location?: string;
  attempt: number;
  step: number;
  loss?: number;
  heartbeatAgeSec?: number;
  gpu?: Probe["gpu"];
  exitCode?: number | null;
  checkpoints: string[];
  evals: Array<{ step: number; eval_loss: number }>;
  logTail: string;
  evidence: string;
}

function evalRegressed(evals: Probe["evals"]): boolean {
  if (evals.length < 3) return false;
  let bestIndex = 0;
  evals.forEach((e, i) => { if (e.eval_loss < evals[bestIndex].eval_loss) bestIndex = i; });
  const last = evals.at(-1)!;
  return evals.length - 1 - bestIndex >= 2 && last.eval_loss > evals[bestIndex].eval_loss * 1.15;
}

/**
 * Second way to look at the trainer when a kernel exec hangs or drops its connection: read the files the
 * trainer writes through the Colab file API. It cannot see the trainer pid, so "alive" means the current
 * attempt has no exit code yet; a dead trainer then shows up as a stale heartbeat.
 */
async function fileProbe(attempt: Attempt): Promise<Probe | undefined> {
  const RUN = "/content/run";
  const current = (await readRemoteFile(`${RUN}/train.attempt`))?.trim();
  if (current === undefined) return undefined;
  const exitRaw = (await readRemoteFile(`${RUN}/exit_code`))?.trim();
  const exitCode = exitRaw !== undefined && /^-?\d+$/.test(exitRaw) ? Number(exitRaw) : null;
  let heartbeat: Probe["heartbeat"] = null;
  let heartbeatAge: number | undefined;
  try {
    const raw = await readRemoteFile(`${RUN}/heartbeat.json`);
    if (raw) {
      heartbeat = JSON.parse(raw) as Probe["heartbeat"];
      const ts = Number(heartbeat?.ts);
      if (Number.isFinite(ts)) heartbeatAge = Math.max(0, Math.round(Date.now() / 1000 - ts));
    }
  } catch {
    heartbeat = null;
  }
  const names = (await listRemote(attempt.outputDir)) ?? [];
  const checkpoints = names
    .map((name) => /^checkpoint-(\d+)\/?$/.exec(name))
    .filter((m): m is RegExpExecArray => m !== null)
    .map((m) => ({ name: `checkpoint-${m[1]}`, step: Number(m[1]) }))
    .sort((a, b) => a.step - b.step);
  const log = await readRemoteFile(`${RUN}/train-${attempt.n}.log`);
  return {
    attempt: current,
    alive: current === String(attempt.n) && exitCode === null,
    exit_code: exitCode,
    heartbeat,
    ...(heartbeatAge !== undefined ? { heartbeat_age_sec: heartbeatAge } : {}),
    log_tail: (log ?? "").split(/\r|\n/).slice(-60).join("\n").slice(-6000),
    checkpoints,
    evals: []
  };
}

/** One look at the trainer: status, step, evidence. Never throws for an expected failure. */
async function lookOnce(state: CrewState, attempt: Attempt & { expectedStep?: number; regressionReported?: boolean; evalRegressionReported?: boolean }): Promise<WatchReport | undefined> {
  // Declared before any early return: base() reads them, and a lost session returns before the probe exists.
  let probe: Probe | undefined;
  let step = state.maxStepSeen;
  let viaFiles = false;
  try {
    probe = (await execPython(PROBE, { NW_ATTEMPT: String(attempt.n), NW_OUTPUT_DIR: attempt.outputDir }, 180)) as unknown as Probe;
  } catch (error) {
    // A hung kernel exec is not a lost session: only the Colab API saying the session is gone counts.
    if (error instanceof ColabError && (error.sessionLost || !(await sessionExists()))) {
      return base("session_lost", "session_lost", { evidence: (error as Error).message.slice(0, 600) });
    }
    probe = await fileProbe(attempt);
    if (!probe) {
      log(state.runId, "watch.probe_failed", { error: (error as Error).message.slice(0, 300) });
      return undefined;
    }
    viaFiles = true;
    log(state.runId, "watch.probe_via_files", { error: (error as Error).message.slice(0, 200), step: probe.heartbeat?.step, heartbeatAgeSec: probe.heartbeat_age_sec });
  }

  step = Number(probe.heartbeat?.step ?? 0);
  if (step > state.maxStepSeen) state.maxStepSeen = step;
  state.lastHeartbeat = probe.heartbeat ?? undefined;
  saveState(state);
  // Packing a checkpoint needs a working kernel exec; skip it while execs are failing.
  if (!viaFiles) await syncLatest(state, attempt, probe.checkpoints);

  function base(status: WatchStatus, signature: string, extra: Partial<WatchReport> = {}): WatchReport {
    return {
      eventId: "",
      status,
      signature,
      attempt: attempt.n,
      step,
      loss: probe?.heartbeat?.loss,
      heartbeatAgeSec: probe?.heartbeat_age_sec,
      gpu: probe?.gpu,
      exitCode: probe?.exit_code,
      checkpoints: (probe?.checkpoints ?? []).map((c) => c.name),
      evals: (probe?.evals ?? []).slice(-6),
      logTail: truncateTail(probe?.log_tail ?? "", 2500),
      evidence: "",
      ...extra
    };
  }

  if (!probe.alive) {
    if (probe.exit_code === 0) return base("finished", "exit_0");
    const failure = classifyFailure(probe.log_tail);
    const signature = probe.exit_code === null ? (failure.signature === "unknown" ? "killed" : failure.signature) : failure.signature;
    return base("crashed", signature, failure.location ? { location: failure.location } : {});
  }
  if (attempt.expectedStep && !attempt.regressionReported && probe.heartbeat && step > 0 && step < attempt.expectedStep) {
    attempt.regressionReported = true;
    saveState(state);
    return base("step_regression", "resumed_older_checkpoint", {
      evidence: `Before the restart the newest checkpoint on disk was step ${attempt.expectedStep}. After resuming with --resume-from auto the trainer reports step ${step}. Checkpoints on disk: ${probe.checkpoints.map((c) => c.name).join(", ")}.`
    });
  }
  if (!attempt.evalRegressionReported && evalRegressed(probe.evals)) {
    attempt.evalRegressionReported = true;
    saveState(state);
    return base("eval_regression", "eval_loss_rising");
  }
  const startedAgoMin = (Date.now() - new Date(attempt.startedAt).getTime()) / 60_000;
  const stale = probe.heartbeat ? (probe.heartbeat_age_sec ?? 0) > settings.staleMin * 60 : startedAgoMin > settings.staleMin * 2;
  if (stale) return base("stalled", "no_heartbeat");
  return base("running", "healthy");
}

// ---------------------------------------------------------------- tools

/** Tool results go through JSON once, so `undefined` fields vanish and the value is plain JSON. */
function crewTool(definition: {
  name: string;
  description: string;
  inputSchema: JsonObject;
  annotations: { readOnly?: boolean; idempotent?: boolean };
  run: (input: JsonObject) => unknown;
}) {
  return tool({
    name: definition.name,
    description: definition.description,
    inputSchema: definition.inputSchema,
    annotations: definition.annotations,
    execute: async (input: JsonObject) => JSON.parse(JSON.stringify((await definition.run(input)) ?? null)) as JsonValue
  });
}

export const missionIntake = crewTool({
  name: "mission_intake",
  description: "Open (or reopen) the night: read the mission, the handed-over config and the data, and start the crew's durable state.",
  inputSchema: RUN_ID,
  annotations: { readOnly: true },
  run: ({ runId }) => {
    const id = cleanRunId(runId);
    // Two runs on one run ID would share one crew state and fight over the GPU. Refuse the second.
    const idle = minutesSinceActive(id);
    if (idle !== undefined && idle < settings.watchWindowMin + 15) {
      throw new Error(`run "${id}" is already active (last log ${idle.toFixed(1)} min ago). Use Continue on that run, or pick a new runId.`);
    }
    const resumed = existsSync(join(runDir(id), "crew-state.json"));
    const state = loadState(id);
    const raw = join(MISSION_DIR, "data", "raw_train.jsonl");
    if (!existsSync(raw)) {
      state.blocked = "mission data missing: run `npm run seed` before the night";
      saveState(state);
    }
    const lines = existsSync(raw) ? readFileSync(raw, "utf8").split("\n").filter(Boolean).length : 0;
    const labels = JSON.parse(readFileSync(join(MISSION_DIR, "data", "labels.json"), "utf8")) as { categories: string[]; intents: string[] };
    log(state.runId, resumed ? "night.reopened" : "night.started", { budgetHours: settings.budgetHours, deadlineAt: state.deadlineAt, rawRows: lines });
    const facts = {
      resumed,
      hoursLeft: Number(hoursLeft(state).toFixed(2)),
      rawTrainRows: lines,
      categories: labels.categories.length,
      intents: labels.intents.length,
      handedOverConfig: state.config,
      gpu: settings.gpu,
      blocked: state.blocked ?? null
    };
    return { ...facts, brief: JSON.stringify(facts) };
  }
});

export const recordPlan = crewTool({
  name: "record_plan",
  description: "Save the night lead's plan so the Builder briefs and the morning report can use it.",
  inputSchema: { ...RUN_ID, plan: { type: "string", maxLength: 20000 } },
  annotations: { idempotent: true },
  run: ({ runId, plan }) => {
    const state = loadState(cleanRunId(runId));
    state.plan = String(plan).trim().slice(0, 6000);
    saveState(state);
    log(state.runId, "plan.recorded", { chars: state.plan.length });
    return { saved: true, chars: state.plan.length };
  }
});

export const tirionBuild = crewTool({
  name: "tirion_build",
  description: "Hand one build stage to Tirion: write the stage's code in mission/work from MISSION.md and the contract tests.",
  inputSchema: { ...RUN_ID, stage: { type: "string", enum: [...STAGES] } },
  annotations: { idempotent: true },
  run: async ({ runId, stage: rawStage }) => {
    const state = loadState(cleanRunId(runId));
    const stage = asStage(rawStage);
    const blocked = skipped(state, "tirion_build");
    if (blocked) return { stage, ...blocked };
    const record = (state.build[stage] ??= { passes: 0, passed: false, sessions: [] });
    if (record.passed) return { stage, skipped: true, reason: "contract tests already pass" };
    // A previous build pass that already leaves the tests green needs no new Tirion call.
    if (record.passes === 0) {
      const precheck = await contractTests(stage);
      if (precheck.passed) {
        record.passed = true;
        saveState(state);
        log(state.runId, "build.already_green", { stage });
        return { stage, skipped: true, reason: "contract tests already pass with the code on disk" };
      }
    }
    const result = await runTirion(state, stage, buildBrief(stage, state.plan ?? "", record.lastFailure));
    record.sessions.push(result.sessionId);
    saveState(state);
    return { stage, ok: result.ok, sessionId: result.sessionId, changedFiles: result.changedFiles, rejected: result.rejected ?? null, durationSec: result.durationSec, answer: result.answer.slice(0, 1500), transcript: result.transcript };
  }
});

export const runContractTests = crewTool({
  name: "contract_tests",
  description: "Run the mission's contract tests for one build stage on the laptop and record the result.",
  inputSchema: { ...RUN_ID, stage: { type: "string", enum: [...STAGES] } },
  annotations: { idempotent: true },
  run: async ({ runId, stage: rawStage }) => {
    const state = loadState(cleanRunId(runId));
    const stage = asStage(rawStage);
    const record = (state.build[stage] ??= { passes: 0, passed: false, sessions: [] });
    if (state.blocked && !record.passed) return { stage, passed: false, skipped: true, reason: state.blocked };
    if (record.passed) return { stage, passed: true, passes: record.passes };
    const result = await contractTests(stage);
    record.passes += 1;
    record.passed = result.passed;
    record.lastFailure = result.passed ? undefined : result.output;
    if (!result.passed && record.passes >= 3) state.blocked = `contract tests for ${stage} still fail after 3 Tirion passes`;
    saveState(state);
    log(state.runId, "contract_tests", { stage, passed: result.passed, pass: record.passes });
    return { stage, passed: result.passed, passes: record.passes, failureTail: result.passed ? "" : result.output.slice(-1500) };
  }
});

export const dataGate = crewTool({
  name: "data_gate",
  description: "Run the Builder's data gate on the raw training data: quarantine bad rows, normalize drifted rows, drop duplicates and eval leakage.",
  inputSchema: RUN_ID,
  annotations: { idempotent: true },
  run: async ({ runId }) => {
    const state = loadState(cleanRunId(runId));
    const blocked = skipped(state, "data_gate");
    if (blocked) return blocked;
    const result = await runProcess(settings.python, [
      "work/data_gate.py", "--raw", "data/raw_train.jsonl", "--eval", "data/eval.jsonl", "--out-dir", "data/clean"
    ], { cwd: MISSION_DIR, timeoutMs: 10 * 60_000 });
    const reportPath = join(MISSION_DIR, "data", "clean", "report.json");
    if (result.code !== 0 || !existsSync(reportPath)) {
      state.blocked = `data gate failed: ${truncateTail(result.stderr, 500)}`;
      saveState(state);
      return { ok: false, error: state.blocked };
    }
    const report = JSON.parse(readFileSync(reportPath, "utf8")) as Record<string, unknown>;
    if (!state.dataReport) {
      for (const [key, kind] of [["quarantined", "data_malformed_rows"], ["normalized", "data_schema_drift"], ["leaked", "data_eval_leakage"], ["duplicates", "data_duplicates"]] as const) {
        const count = Number(report[key] ?? 0);
        if (count > 0) recordIncident(state, { kind, detail: `${count} rows`, action: key === "normalized" ? "normalized" : "removed from training set", outcome: "handled before training" });
      }
    }
    state.dataReport = report;
    saveState(state);
    log(state.runId, "data_gate.done", report);
    return { ok: true, report };
  }
});

export const gpuPreflight = crewTool({
  name: "gpu_preflight",
  description: "Get a Colab GPU session, upload the mission code and clean data, install training packages, and report GPU type, VRAM and bf16 support.",
  inputSchema: RUN_ID,
  annotations: { idempotent: true },
  run: async ({ runId }) => {
    const state = loadState(cleanRunId(runId));
    const blocked = skipped(state, "gpu_preflight");
    if (blocked) return blocked;
    try {
      const pre = await prepareSession(state);
      if (!pre.ready) {
        recordIncident(state, { kind: "gpu_unavailable", detail: String(pre.error ?? pre.probe_error ?? "no CUDA device").slice(0, 500), action: "launch will retry with a new session" });
      }
      const warnings: string[] = [];
      if (pre.ready && state.config.bf16 === true && pre.bf16 !== true) warnings.push(`config asks for bf16 but ${String(pre.gpu)} has no bf16 support`);
      return { ...pre, warnings, brief: JSON.stringify({ gpu: pre.gpu, vram_gb: pre.vram_gb, bf16: pre.bf16, warnings }) };
    } catch (error) {
      recordIncident(state, { kind: "gpu_unavailable", detail: (error as Error).message.slice(0, 500) });
      return { ready: false, error: (error as Error).message.slice(0, 800) };
    }
  }
});

export const launchTraining = crewTool({
  name: "launch_training",
  description: "Start the first training attempt on the GPU with the handed-over config. Safe to repeat: a running attempt is left alone.",
  inputSchema: RUN_ID,
  annotations: { idempotent: true },
  run: async ({ runId }) => {
    const state = loadState(cleanRunId(runId));
    const blocked = skipped(state, "launch_training");
    if (blocked) return blocked;
    const attempt = currentAttempt(state) ?? newAttempt(state, "initial run with the handed-over config", { sameDir: false, resumeFrom: "none" });
    try {
      return { attempt: attempt.n, ...(await launch(state, attempt)) };
    } catch (error) {
      log(state.runId, "training.launch_failed", { error: (error as Error).message.slice(0, 300) });
      return { attempt: attempt.n, launched: false, error: (error as Error).message.slice(0, 800) };
    }
  }
});

export const watchTraining = crewTool({
  name: "watch_training",
  description: "Watch the training attempt for up to one watch window. Returns early on a crash, finish, stall, lost session, step regression or eval regression.",
  inputSchema: RUN_ID,
  annotations: { idempotent: true, readOnly: true },
  run: async ({ runId }) => {
    const state = loadState(cleanRunId(runId));
    const attempt = currentAttempt(state) as (Attempt & { expectedStep?: number }) | undefined;
    const finish = (report: WatchReport): Record<string, unknown> => {
      state.eventSeq += 1;
      report.eventId = `ev-${state.eventSeq}`;
      writeJsonAtomic(join(runDir(state.runId), "last-watch.json"), report);
      saveState(state);
      log(state.runId, `watch.${report.status}`, { eventId: report.eventId, attempt: report.attempt, step: report.step, loss: report.loss, signature: report.signature });
      const crew = crewSummary(state);
      return { ...report, crew, brief: JSON.stringify({ ...report, crew }) };
    };
    const empty = (status: WatchStatus, signature: string, evidence = ""): WatchReport => ({
      eventId: "", status, signature, attempt: attempt?.n ?? 0, step: state.maxStepSeen, checkpoints: [], evals: [], logTail: "", evidence
    });
    if (state.blocked && !attempt) return finish(empty("budget_exhausted", "blocked", state.blocked));
    if (!attempt) return finish(empty("not_started", "no_attempt"));
    const deadline = Date.now() + settings.watchWindowMin * 60_000;
    const reserveHours = settings.reserveMin / 60;
    // A pause the crew chose earlier: wait it out (within this watch window), then look again.
    if (state.cooldownUntil && new Date(state.cooldownUntil).getTime() > Date.now()) {
      const waitMs = Math.min(new Date(state.cooldownUntil).getTime() - Date.now(), settings.watchWindowMin * 60_000);
      log(state.runId, "crew.cooldown", { until: state.cooldownUntil, waitMin: Math.round(waitMs / 60_000) });
      await sleep(waitMs);
      if (new Date(state.cooldownUntil).getTime() > Date.now()) {
        return finish(empty("cooling_down", "cooldown", `pausing until ${state.cooldownUntil} before trying again`));
      }
    }
    let last: WatchReport | undefined;
    while (true) {
      if (hoursLeft(state) <= reserveHours) return finish({ ...(last ?? empty("budget_exhausted", "deadline")), status: "budget_exhausted", signature: "deadline" });
      const report = await lookOnce(state, attempt);
      if (report) {
        last = report;
        if (report.status !== "running") return finish(report);
      }
      if (Date.now() >= deadline) return finish(last ?? empty("stalled", "probe_failed", "the GPU session did not answer during the whole watch window"));
      await sleep(settings.pollSec * 1000);
    }
  }
});

function readLastWatch(runId: string): WatchReport {
  return JSON.parse(readFileSync(join(runDir(runId), "last-watch.json"), "utf8")) as WatchReport;
}

/** Apply allowlisted config changes and record them. */
function applyChanges(state: CrewState, decision: Decision): void {
  if (Object.keys(decision.changes).length === 0) return;
  Object.assign(state.config, decision.changes);
  state.configHistory.push({ at: new Date().toISOString(), changes: decision.changes, reason: decision.reason });
}

/**
 * Before morning the crew never quits. When it gives up on something, it pauses (10, 20, 30 min...),
 * clears that incident's retry count and tries again. At the end of the night it finishes.
 */
function startCooldown(state: CrewState, kind: string, reason: string): Record<string, unknown> {
  state.cooldowns = (state.cooldowns ?? 0) + 1;
  const minutes = Math.min(settings.cooldownMaxMin, settings.cooldownFirstMin * state.cooldowns);
  const latest = new Date(state.deadlineAt).getTime() - settings.reserveMin * 60_000;
  state.cooldownUntil = new Date(Math.min(Date.now() + minutes * 60_000, latest)).toISOString();
  state.relaunchCounts[kind] = 0;
  state.blocked = undefined;
  log(state.runId, "crew.cooldown_started", { kind, minutes, until: state.cooldownUntil, reason });
  return { action: "cooldown", cooldownMin: minutes, until: state.cooldownUntil, done: false };
}

function hoursForWork(state: CrewState): number {
  return hoursLeft(state) - settings.reserveMin / 60;
}

/** Score one attempt's newest checkpoint on the eval slice while its GPU session is still up. */
async function evaluateAttempt(state: CrewState, attempt: Attempt): Promise<Record<string, unknown>> {
  const probe = (await execPython(PROBE, { NW_ATTEMPT: String(attempt.n), NW_OUTPUT_DIR: attempt.outputDir }, 180)) as unknown as Probe;
  const last = probe.checkpoints.at(-1);
  if (!last) return { evaluated: false, reason: "no checkpoint on the GPU session" };
  const checkpoint = `${attempt.outputDir}/${last.name}`;
  log(state.runId, "evaluate.started", { attempt: attempt.n, checkpoint, rows: settings.evalRows });
  const result = await execPython(EVALUATE, {
    NW_CHECKPOINTS: JSON.stringify([checkpoint]),
    NW_CONFIG_PATH: `/content/run/config-eval-${attempt.n}.json`,
    NW_CONFIG_JSON: JSON.stringify(attempt.config),
    NW_EVAL_ROWS: String(settings.evalRows)
  }, 3600);
  const score = ((result.scores as Array<Record<string, unknown>>) ?? [])[0] ?? { error: "no score returned" };
  const entry = { attempt: attempt.n, purpose: attempt.purpose, checkpoint: last.name, learningRate: attempt.config.learning_rate, rows: settings.evalRows, ...score };
  (state.attemptEvals ??= {})[String(attempt.n)] = entry;
  saveState(state);
  log(state.runId, "evaluate.done", { attempt: attempt.n, checkpoint: last.name, json_valid_rate: score.json_valid_rate, category_accuracy: score.category_accuracy, intent_accuracy: score.intent_accuracy });
  return entry;
}

/** Follow-up experiments for the rest of the night, tried in order after the first run finishes. */
const FOLLOW_UPS: Array<{ changes: Record<string, JsonValue>; purpose: string }> = [
  { changes: { learning_rate: 0.0001 }, purpose: "comparison: half the learning rate" },
  { changes: { learning_rate: 0.0004 }, purpose: "comparison: double the learning rate" },
  { changes: { learning_rate: 0.00005 }, purpose: "comparison: quarter the learning rate" }
];

/** After a run finishes: launch the next experiment if it fits before morning, else stand by. */
async function nextExperiment(state: CrewState, finished: Attempt): Promise<Record<string, unknown>> {
  const index = state.experimentsLaunched ?? 0;
  const runHours = (new Date(finished.endedAt ?? Date.now()).getTime() - new Date(finished.startedAt).getTime()) / 3_600_000;
  const left = hoursForWork(state);
  const plan = FOLLOW_UPS[index];
  if (!plan || left < 0.5) {
    state.cooldownUntil = new Date(new Date(state.deadlineAt).getTime() - settings.reserveMin * 60_000).toISOString();
    log(state.runId, "crew.standby", { reason: plan ? "too little time left for another run" : "all planned experiments done", until: state.cooldownUntil });
    return { action: "standby", until: state.cooldownUntil };
  }
  // A shorter run when a full one would not finish before morning.
  const epochs = left >= runHours * 1.1 ? Number(state.config.num_train_epochs ?? 2) : 1;
  const changes: Record<string, JsonValue> = { ...plan.changes, ...(epochs !== Number(state.config.num_train_epochs ?? 2) ? { num_train_epochs: epochs } : {}) };
  Object.assign(state.config, changes);
  state.configHistory.push({ at: new Date().toISOString(), changes, reason: `${plan.purpose}; ${left.toFixed(1)} h of work time left` });
  state.experimentsLaunched = index + 1;
  state.comparisonLaunched = true;
  const next = newAttempt(state, plan.purpose, { sameDir: false, resumeFrom: "none" });
  await launch(state, next);
  return { action: "relaunch", experiment: plan.purpose, changes, attempt: next.n };
}

async function repair(state: CrewState, report: WatchReport, decision: Decision): Promise<{ fixed: boolean; detail: string }> {
  const before = snapshotCode();
  const result = await runTirion(state, "repair", repairBrief({
    status: report.status,
    signature: report.signature,
    ...(report.location ? { location: report.location } : {}),
    hint: decision.repairHint || decision.reason,
    logTail: report.logTail,
    evidence: report.evidence
  }));
  const tests = await contractTests("trainer");
  let regression = { passed: true, output: "" };
  if (existsSync(join(MISSION_DIR, "work", "test_regression.py"))) {
    const run = await runProcess(settings.python, ["-m", "unittest", "-v", "work.test_regression"], { cwd: MISSION_DIR, timeoutMs: 120_000 });
    regression = { passed: run.code === 0, output: truncateTail(`${run.stderr}\n${run.stdout}`, 1500) };
  }
  if (!result.ok || !tests.passed || !regression.passed || result.changedFiles.length === 0) {
    const added = restoreCode(before);
    const detail = `repair rejected (tirion ok=${result.ok}, contract tests ${tests.passed ? "pass" : "fail"}, regression test ${regression.passed ? "pass" : "fail"}, files changed ${result.changedFiles.length}); code rolled back${added.length ? `; new files left for review: ${added.join(", ")}` : ""}`;
    log(state.runId, "repair.rejected", { sessionId: result.sessionId, detail });
    return { fixed: false, detail };
  }
  log(state.runId, "repair.accepted", { sessionId: result.sessionId, changedFiles: result.changedFiles });
  return { fixed: true, detail: `Tirion session ${result.sessionId} changed ${result.changedFiles.join(", ")}; contract and regression tests pass. ${result.answer.slice(0, 600)}` };
}

export const recoveryAct = crewTool({
  name: "recovery_act",
  description: "Check the SRE's decision against the allowlist and carry it out: continue, relaunch with allowed config changes, hand a code defect to Tirion, open a new GPU session, or finish.",
  inputSchema: { ...RUN_ID, decision: { type: "string", maxLength: 20000 } },
  annotations: { idempotent: true },
  run: async ({ runId, decision: rawDecision }) => {
    const state = loadState(cleanRunId(runId));
    const report = readLastWatch(state.runId);
    const done = state.applied[report.eventId];
    if (done) return { ...done, replayed: true };

    const check = validateDecision(String(rawDecision), report.status, report.signature, state.config);
    const decision = check.decision;
    const kind = report.status === "crashed" ? `crash:${report.signature}` : report.status;
    let outcome: Record<string, unknown> = { eventId: report.eventId, status: report.status, signature: report.signature, action: decision.action, agentAccepted: check.accepted, policyNote: check.note, reason: decision.reason, changes: decision.changes, done: false };
    const attempt = currentAttempt(state) as (Attempt & { expectedStep?: number }) | undefined;
    const latestStep = Math.max(0, ...report.checkpoints.map((name) => Number(name.replace("checkpoint-", "")) || 0));

    const counted = ["relaunch", "tirion_repair", "new_session"].includes(decision.action);
    const morning = report.status === "budget_exhausted";
    if (counted) {
      state.relaunchCounts[kind] = (state.relaunchCounts[kind] ?? 0) + 1;
      // Free Colab GPUs drop often; a lost session is the environment, not a crew mistake.
      const limit = kind === "session_lost" ? settings.maxSessionLosses : settings.maxRelaunchesPerIncident;
      if (state.relaunchCounts[kind] > limit) {
        outcome = { ...outcome, ...startCooldown(state, kind, `${kind} happened more than ${limit} times in a row`), limitHit: true };
      }
    }
    // Giving up before morning becomes a pause, not the end of the night.
    if (!morning && decision.action === "stop" && !outcome.limitHit) {
      outcome = { ...outcome, ...startCooldown(state, kind, decision.reason || "the SRE chose to stop") };
    }
    const incident = report.status === "running" || report.status === "cooling_down"
      ? undefined
      : recordIncident(state, { kind, step: report.step, detail: report.evidence || report.logTail.split("\n").slice(-3).join(" | ").slice(0, 400), action: String(outcome.action) });

    try {
      if (outcome.action === "cooldown") {
        // paused above; the next watch waits it out and looks again
      } else if (decision.action === "continue") {
        // nothing to do
      } else if (decision.action === "finish" || decision.action === "stop") {
        if (attempt && !attempt.endedAt) {
          attempt.endedAt = new Date().toISOString();
          attempt.outcome = report.status === "finished" ? "finished" : morning ? "stopped at morning" : decision.action;
          saveState(state);
        }
        if (report.status === "finished" && attempt && !morning) {
          // Score it now, while this GPU session is alive, then use the rest of the night.
          try {
            outcome = { ...outcome, evaluation: await evaluateAttempt(state, attempt) };
          } catch (error) {
            log(state.runId, "evaluate.failed", { attempt: attempt.n, error: (error as Error).message.slice(0, 300) });
            outcome = { ...outcome, evaluation: { evaluated: false, reason: (error as Error).message.slice(0, 300) } };
          }
          outcome = { ...outcome, ...(await nextExperiment(state, attempt)) };
        } else {
          state.finished = true;
          outcome = { ...outcome, done: true };
        }
      } else if (decision.action === "relaunch") {
        applyChanges(state, decision);
        const fresh = "learning_rate" in decision.changes || latestStep === 0;
        const next = newAttempt(state, `relaunch after ${kind}`, {
          sameDir: !fresh,
          resumeFrom: fresh ? "none" : "auto",
          ...(fresh ? {} : { expectedStep: latestStep })
        });
        await launch(state, next);
        outcome = { ...outcome, attempt: next.n, resumeFrom: next.resumeFrom };
      } else if (decision.action === "tirion_repair") {
        const fix = await repair(state, report, decision);
        outcome = { ...outcome, repair: fix.detail, repaired: fix.fixed };
        if (fix.fixed) {
          await prepareSession(state);
          const next = newAttempt(state, `relaunch after Tirion repair of ${kind}`, { sameDir: true, resumeFrom: latestStep > 0 ? "auto" : "none", ...(latestStep > 0 ? { expectedStep: latestStep } : {}) });
          await launch(state, next);
          outcome = { ...outcome, attempt: next.n };
        } else {
          state.blocked = `code defect not repaired: ${fix.detail}`;
          outcome = { ...outcome, ...startCooldown(state, kind, state.blocked) };
        }
      } else if (decision.action === "new_session") {
        // A hung exec can look like a lost session. If the session still exists and the current attempt is
        // still writing heartbeats, leave it running: relaunching would kill it and start again from step 0.
        const live = attempt && !attempt.endedAt && (await sessionExists()) ? await fileProbe(attempt) : undefined;
        const liveAge = live?.heartbeat_age_sec;
        if (live?.alive && live.heartbeat && liveAge !== undefined && liveAge < settings.staleMin * 60) {
          state.relaunchCounts[kind] = Math.max(0, (state.relaunchCounts[kind] ?? 1) - 1);
          const liveStep = Number(live.heartbeat.step ?? 0);
          if (liveStep > state.maxStepSeen) state.maxStepSeen = liveStep;
          outcome = { ...outcome, action: "continue", falseAlarm: true, note: `session still exists and attempt ${attempt!.n} wrote a heartbeat ${liveAge}s ago at step ${liveStep}; left it running` };
          log(state.runId, "recovery.false_session_lost", { eventId: report.eventId, attempt: attempt!.n, step: liveStep, heartbeatAgeSec: liveAge });
        } else {
        const pre = await prepareSession(state);
        if (!pre.ready) {
          // No GPU right now (free-tier quota or capacity). Wait and try again instead of hammering Colab.
          outcome = { ...outcome, sessionReady: false, ...startCooldown(state, "gpu_unavailable", String(pre.error ?? "no GPU granted").slice(0, 300)) };
          state.relaunchCounts[kind] = (state.relaunchCounts[kind] ?? 0);
        } else {
          state.cooldowns = 0;
          const synced = state.synced.filter((c) => c.attempt === attempt?.n).at(-1) ?? state.synced.at(-1);
          let restoreTar: string | undefined;
          if (synced) {
            restoreTar = `/content/restore/${basename(synced.localPath)}`;
            await upload(join(PROJECT_ROOT, synced.localPath), restoreTar);
          }
          const next = newAttempt(state, `resume on a new GPU session after ${kind}`, { sameDir: true, resumeFrom: synced ? "auto" : "none", ...(synced ? { expectedStep: synced.step } : {}) });
          await launch(state, next, restoreTar);
          outcome = { ...outcome, attempt: next.n, restoredFrom: synced?.name ?? null };
        }
        }
      }
    } catch (error) {
      outcome = { ...outcome, error: (error as Error).message.slice(0, 800), note: "action failed; the next watch will see the result" };
    }

    if (incident) {
      incident.outcome = String(outcome.repair ?? outcome.error ?? (outcome.attempt ? `attempt ${String(outcome.attempt)} started` : outcome.action));
    }
    state.applied[report.eventId] = outcome;
    saveState(state);
    log(state.runId, "recovery.applied", { eventId: report.eventId, action: outcome.action, agentAccepted: check.accepted, done: outcome.done });
    return outcome;
  }
});

export const evaluateCheckpoints = crewTool({
  name: "evaluate_checkpoints",
  description: "Morning: gather the scores taken after each finished run, and score the newest checkpoint of an unfinished run if a GPU is available.",
  inputSchema: RUN_ID,
  annotations: { idempotent: true },
  run: async ({ runId }) => {
    const state = loadState(cleanRunId(runId));
    if (state.evaluation) return state.evaluation;
    const scores: Array<Record<string, unknown>> = Object.values(state.attemptEvals ?? {});
    const attempt = currentAttempt(state);
    // The run still going at morning has no score yet: score its newest checkpoint (on the GPU, or restored from the laptop copy).
    if (attempt && attempt.outcome !== "finished" && !state.attemptEvals?.[String(attempt.n)]) {
      try {
        if (!(await sessionAlive())) {
          const synced = state.synced.filter((c) => c.attempt === attempt.n).at(-1);
          if (!synced) throw new Error("no laptop copy of a checkpoint for the last run");
          const pre = await prepareSession(state);
          if (!pre.ready) throw new Error(`no GPU for the morning evaluation: ${String(pre.error ?? "")}`.slice(0, 300));
          const tar = `/content/restore/${basename(synced.localPath)}`;
          await upload(join(PROJECT_ROOT, synced.localPath), tar);
          const result = await execPython(EVALUATE, {
            NW_CHECKPOINTS: JSON.stringify([`/content/restore-eval/${synced.name}`]),
            NW_CONFIG_PATH: `/content/run/config-eval-${attempt.n}.json`,
            NW_CONFIG_JSON: JSON.stringify(attempt.config),
            NW_RESTORE_TARS: JSON.stringify([tar]),
            NW_RESTORE_DIR: "/content/restore-eval",
            NW_EVAL_ROWS: String(settings.evalRows)
          }, 3600);
          const score = ((result.scores as Array<Record<string, unknown>>) ?? [])[0] ?? {};
          scores.push({ attempt: attempt.n, purpose: attempt.purpose, checkpoint: synced.name, learningRate: attempt.config.learning_rate, rows: settings.evalRows, unfinished: true, ...score });
        } else {
          scores.push({ ...(await evaluateAttempt(state, attempt)), unfinished: true });
        }
      } catch (error) {
        log(state.runId, "evaluate.failed", { attempt: attempt.n, error: (error as Error).message.slice(0, 300) });
        scores.push({ attempt: attempt.n, evaluated: false, reason: (error as Error).message.slice(0, 300) });
      }
    }
    const ranked = scores.filter((s) => typeof s.category_accuracy === "number")
      .sort((a, b) => Number(b.category_accuracy) + Number(b.json_valid_rate) - Number(a.category_accuracy) - Number(a.json_valid_rate));
    state.evaluation = ranked.length > 0
      ? { evaluated: true, rowsPerCheckpoint: settings.evalRows, scores, best: ranked[0] }
      : { evaluated: false, scores, reason: "no checkpoint could be scored" };
    saveState(state);
    log(state.runId, "evaluate.summary", { scored: ranked.length, best: (ranked[0]?.checkpoint as string | undefined) ?? null });
    return state.evaluation;
  }
});

export const nightFacts = crewTool({
  name: "night_facts",
  description: "Collect the night's journal into one fact sheet for the morning reporter.",
  inputSchema: RUN_ID,
  annotations: { readOnly: true },
  run: ({ runId }) => {
    const state = loadState(cleanRunId(runId));
    const facts = {
      runId: state.runId,
      startedAt: state.startedAt,
      endedAt: new Date().toISOString(),
      blocked: state.blocked ?? null,
      gpu: state.session ?? null,
      data: state.dataReport ?? null,
      build: Object.fromEntries(Object.entries(state.build).map(([stage, b]) => [stage, { passed: b.passed, tirionPasses: b.passes, sessions: b.sessions }])),
      tirionCalls: state.tirionCalls,
      attempts: state.attempts.map((a) => ({ n: a.n, purpose: a.purpose, resumeFrom: a.resumeFrom, outcome: a.outcome ?? "running", startedAt: a.startedAt, endedAt: a.endedAt ?? null })),
      configChanges: state.configHistory,
      finalConfig: state.config,
      incidents: state.incidents.map((i) => ({ at: i.at, kind: i.kind, step: i.step ?? null, action: i.action, outcome: i.outcome })),
      maxStepSeen: state.maxStepSeen,
      syncedCheckpoints: state.synced.map((c) => ({ attempt: c.attempt, name: c.name, localPath: c.localPath })),
      evaluation: state.evaluation ?? null,
      hoursWorked: Number(((Date.now() - new Date(state.startedAt).getTime()) / 3_600_000).toFixed(2)),
      nightBudgetHours: settings.budgetHours,
      pauses: state.cooldowns ?? 0,
      followUpExperiments: state.experimentsLaunched ?? 0
    };
    writeJsonAtomic(join(runDir(state.runId), "night-facts.json"), facts);
    return { ...facts, brief: JSON.stringify(facts) };
  }
});

export const publishReport = crewTool({
  name: "publish_report",
  description: "Write the morning report: the reporter's text followed by the fact tables it was written from.",
  inputSchema: { ...RUN_ID, report: { type: "string", maxLength: 60000 } },
  annotations: { idempotent: true },
  run: ({ runId, report }) => {
    const state = loadState(cleanRunId(runId));
    const facts = JSON.parse(readFileSync(join(runDir(state.runId), "night-facts.json"), "utf8")) as Record<string, unknown>;
    const incidents = (facts.incidents as Array<Record<string, unknown>>) ?? [];
    const attempts = (facts.attempts as Array<Record<string, unknown>>) ?? [];
    const written = String(report).trim();
    // The reporter model was down: write a plain report from the facts so the morning still has one.
    const body = written && written !== "MODEL_UNAVAILABLE" ? written : [
      "# FineTune NightWatch: morning report",
      "",
      "_The reporter model did not answer, so this report was written from the record without it._",
      "",
      "## Bottom line",
      `The crew worked ${String(facts.hoursWorked)} of ${String(facts.nightBudgetHours)} hours, reached training step ${String(facts.maxStepSeen)}, logged ${incidents.length} incidents and paused ${String(facts.pauses)} times.`,
      `Evaluation: ${JSON.stringify(facts.evaluation)}`
    ].join("\n");
    const lines = [
      body,
      "",
      "---",
      "",
      "## Appendix: the record this report was written from",
      "",
      "### Incidents",
      "",
      "| Time (UTC) | Kind | Step | Action | Outcome |",
      "|---|---|---|---|---|",
      ...incidents.map((i) => `| ${String(i.at).slice(11, 19)} | ${String(i.kind)} | ${i.step ?? ""} | ${String(i.action ?? "")} | ${String(i.outcome ?? "").replace(/\|/g, "/").slice(0, 160)} |`),
      "",
      "### Training attempts",
      "",
      "| # | Purpose | Resume | Outcome |",
      "|---|---|---|---|",
      ...attempts.map((a) => `| ${String(a.n)} | ${String(a.purpose)} | ${String(a.resumeFrom)} | ${String(a.outcome)} |`),
      "",
      "### Final config",
      "",
      "```json",
      JSON.stringify(facts.finalConfig, null, 2),
      "```",
      "",
      `Evaluation: \`${JSON.stringify(facts.evaluation)}\``,
      "",
      `Full journal: \`runs/${state.runId}/agent.log\`, \`incidents.jsonl\`, \`crew-state.json\`.`
    ];
    const path = join(runDir(state.runId), "morning-report.md");
    ensureDir(runDir(state.runId));
    writeFileSync(path, `${lines.join("\n")}\n`);
    state.reportPath = relative(PROJECT_ROOT, path);
    saveState(state);
    log(state.runId, "report.published", { path: state.reportPath });
    return { path: state.reportPath, incidents: incidents.length, attempts: attempts.length };
  }
});

export const ALL_TOOLS = [
  missionIntake, recordPlan, tirionBuild, runContractTests, dataGate, gpuPreflight,
  launchTraining, watchTraining, recoveryAct, evaluateCheckpoints, nightFacts, publishReport
];
