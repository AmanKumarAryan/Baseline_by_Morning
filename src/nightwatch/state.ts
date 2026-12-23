import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { ShiftLogger } from "../logger.ts";
import { appendJsonLine, readJsonFile, writeJsonAtomic } from "../util/fs.ts";
import { MISSION_DIR, runDir, settings } from "./settings.ts";

export type TrainConfig = Record<string, unknown>;

export interface Incident {
  id: string;
  at: string;
  kind: string;
  detail: string;
  step?: number;
  action?: string;
  outcome?: string;
}

export interface Attempt {
  n: number;
  startedAt: string;
  outputDir: string;
  resumeFrom: string;
  config: TrainConfig;
  purpose: string;
  endedAt?: string;
  outcome?: string;
  /** Newest checkpoint step on disk when this attempt resumed; a lower first step is a regression. */
  expectedStep?: number;
  regressionReported?: boolean;
  evalRegressionReported?: boolean;
}

export interface SyncedCheckpoint {
  attempt: number;
  name: string;
  step: number;
  localPath: string;
  evalLoss?: number;
}

export interface BuildStage {
  passes: number;
  passed: boolean;
  lastFailure?: string;
  sessions: string[];
}

/** Everything the crew knows about the night. Saved after every change, so a restart picks it up. */
export interface CrewState {
  runId: string;
  startedAt: string;
  deadlineAt: string;
  blocked?: string;
  plan?: string;
  build: Record<string, BuildStage>;
  tirionCalls: number;
  /** Tirion models whose free daily quota ran out tonight. */
  exhaustedModels?: string[];
  dataReport?: Record<string, unknown>;
  config: TrainConfig;
  configHistory: Array<{ at: string; changes: Record<string, unknown>; reason: string }>;
  attempts: Attempt[];
  session?: { name: string; gpu: string; vramGb: number; bf16: boolean; readyAt: string };
  maxStepSeen: number;
  lastHeartbeat?: Record<string, unknown>;
  synced: SyncedCheckpoint[];
  incidents: Incident[];
  relaunchCounts: Record<string, number>;
  eventSeq: number;
  applied: Record<string, Record<string, unknown>>;
  comparisonLaunched: boolean;
  finished: boolean;
  evaluation?: Record<string, unknown>;
  /** Scores of finished attempts, taken right after each finishes while the GPU is still up. */
  attemptEvals?: Record<string, Record<string, unknown>>;
  /** Experiments launched after the first run finished (index into the follow-up plan). */
  experimentsLaunched?: number;
  /** The crew pauses until this time before trying again. */
  cooldownUntil?: string;
  cooldowns?: number;
  reportPath?: string;
}

function statePath(runId: string): string {
  return join(runDir(runId), "crew-state.json");
}

export function missionConfig(): TrainConfig {
  return JSON.parse(readFileSync(join(MISSION_DIR, "config", "train.json"), "utf8")) as TrainConfig;
}

export function loadState(runId: string): CrewState {
  const existing = readJsonFile<CrewState>(statePath(runId));
  if (existing) return existing;
  const now = new Date();
  const state: CrewState = {
    runId,
    startedAt: now.toISOString(),
    deadlineAt: new Date(now.getTime() + settings.budgetHours * 3_600_000).toISOString(),
    build: {},
    tirionCalls: 0,
    config: missionConfig(),
    configHistory: [],
    attempts: [],
    maxStepSeen: 0,
    synced: [],
    incidents: [],
    relaunchCounts: {},
    eventSeq: 0,
    applied: {},
    comparisonLaunched: false,
    finished: false
  };
  saveState(state);
  return state;
}

export function saveState(state: CrewState): void {
  writeJsonAtomic(statePath(state.runId), state);
}

export function stateExists(runId: string): boolean {
  return existsSync(statePath(runId));
}

export function hoursLeft(state: CrewState): number {
  return (new Date(state.deadlineAt).getTime() - Date.now()) / 3_600_000;
}

export function currentAttempt(state: CrewState): Attempt | undefined {
  return state.attempts.at(-1);
}

const loggers = new Map<string, ShiftLogger>();

/** Timestamped run log: runs/<runId>/agent.log and agent.log.jsonl. Each line also refreshes the run's lock. */
export function log(runId: string, event: string, fields: Record<string, unknown> = {}): void {
  let logger = loggers.get(runId);
  if (!logger) {
    logger = new ShiftLogger(runId, join(runDir(runId), ".."));
    loggers.set(runId, logger);
  }
  logger.log(event, fields);
  writeFileSync(lockPath(runId), new Date().toISOString());
}

function lockPath(runId: string): string {
  return join(runDir(runId), ".active");
}

/**
 * Minutes since a run with this ID last wrote to its log, or undefined if it never ran.
 * The crew logs at least every watch window, so a recent value means another run is still active.
 */
export function minutesSinceActive(runId: string): number | undefined {
  const path = lockPath(runId);
  if (!existsSync(path)) return undefined;
  return (Date.now() - statSync(path).mtimeMs) / 60_000;
}

export function recordIncident(state: CrewState, incident: Omit<Incident, "id" | "at">): Incident {
  const full: Incident = { id: `inc-${state.incidents.length + 1}`, at: new Date().toISOString(), ...incident };
  state.incidents.push(full);
  appendJsonLine(join(runDir(state.runId), "incidents.jsonl"), full);
  log(state.runId, "incident", { id: full.id, kind: full.kind, step: full.step, detail: full.detail });
  return full;
}

/** A short view of the state for agent prompts. */
export function crewSummary(state: CrewState): Record<string, unknown> {
  const attempt = currentAttempt(state);
  return {
    hoursLeft: Number(hoursLeft(state).toFixed(2)),
    attempt: attempt ? { n: attempt.n, purpose: attempt.purpose, resumeFrom: attempt.resumeFrom, outcome: attempt.outcome ?? "running" } : null,
    config: state.config,
    maxStepSeen: state.maxStepSeen,
    relaunchCounts: state.relaunchCounts,
    lastIncidents: state.incidents.slice(-5).map((i) => ({ kind: i.kind, action: i.action, outcome: i.outcome })),
    syncedCheckpoints: state.synced.slice(-3).map((c) => `${c.name} (attempt ${c.attempt})`),
    tirionCallsLeft: settings.maxTirionCalls - state.tirionCalls
  };
}
