import { existsSync } from "node:fs";
import { join, resolve } from "node:path";

export const PROJECT_ROOT = resolve(import.meta.dirname, "..", "..");
export const MISSION_DIR = join(PROJECT_ROOT, "mission");

const envFile = join(PROJECT_ROOT, ".env");
if (existsSync(envFile)) process.loadEnvFile(envFile);

function num(name: string, fallback: number): number {
  const raw = process.env[name]?.trim();
  if (!raw) return fallback;
  const value = Number(raw);
  if (!Number.isFinite(value) || value <= 0) throw new Error(`${name} must be a positive number, got "${raw}"`);
  return value;
}

/** Night settings. Every value can be overridden in .env. */
export const settings = {
  /** Omega model for the planner, SRE triage and reporter agents. */
  model: process.env.NIGHTWATCH_MODEL?.trim() || "nvidia:nvidia/nemotron-3.5-lightning-30b-a3b",
  colabSession: process.env.NIGHTWATCH_COLAB_SESSION?.trim() || "nightwatch",
  gpu: process.env.NIGHTWATCH_GPU?.trim() || "T4",
  budgetHours: num("NIGHTWATCH_BUDGET_HOURS", 8),
  /** Minutes kept at the end of the night for the final evaluation and the report. */
  reserveMin: num("NIGHTWATCH_RESERVE_MIN", 45),
  /** Pauses after the crew gives up on something before morning, growing each time: first, then +step, capped. */
  cooldownFirstMin: num("NIGHTWATCH_COOLDOWN_FIRST_MIN", 10),
  cooldownMaxMin: num("NIGHTWATCH_COOLDOWN_MAX_MIN", 30),
  /** Eval rows scored per checkpoint; generation on a T4 is slow, so a fixed slice keeps it under ~15 min. */
  evalRows: num("NIGHTWATCH_EVAL_ROWS", 60),
  /** Longest a single watch step waits before reporting progress. */
  watchWindowMin: num("NIGHTWATCH_WATCH_WINDOW_MIN", 20),
  pollSec: num("NIGHTWATCH_POLL_SEC", 60),
  /** Heartbeat older than this means a stall. */
  staleMin: num("NIGHTWATCH_STALE_MIN", 15),
  maxRelaunchesPerIncident: num("NIGHTWATCH_MAX_RELAUNCHES", 3),
  maxSessionLosses: num("NIGHTWATCH_MAX_SESSION_LOSSES", 12),
  maxTirionCalls: num("NIGHTWATCH_MAX_TIRION_CALLS", 12),
  tirionTimeoutSec: num("NIGHTWATCH_TIRION_TIMEOUT_SEC", 900),
  tirionBin: process.env.TIRION_BIN?.trim() || "tirion",
  tirionProvider: process.env.TIRION_PROVIDER?.trim() || "google",
  /**
   * Cheap Gemini models, tried in order. Each free-tier model has its own daily quota, so when one runs
   * out Tirion moves to the next. Gemma is left out: its 16k input-tokens-per-minute limit is smaller
   * than one Tirion request.
   */
  tirionModels: (process.env.TIRION_MODEL?.trim() || "gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.7-flash,gemini-3.8-flash")
    .split(",").map((m) => m.trim()).filter(Boolean),
  colabBin: process.env.COLAB_BIN?.trim() || "colab",
  python: process.env.NIGHTWATCH_PYTHON?.trim() || "python3",
  /** Leftover budget needed after a finished run to try one comparison run. */
  comparisonMinHours: num("NIGHTWATCH_COMPARISON_MIN_HOURS", 1.5)
} as const;

export function runDir(runId: string): string {
  return join(PROJECT_ROOT, "runs", runId);
}
