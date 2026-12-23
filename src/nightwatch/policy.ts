import { extractJsonObject, type JsonValue } from "../util/json.ts";
import type { TrainConfig } from "./state.ts";

/** What a watch step can report. */
export type WatchStatus =
  | "running"
  | "finished"
  | "crashed"
  | "stalled"
  | "session_lost"
  | "step_regression"
  | "eval_regression"
  | "budget_exhausted"
  | "cooling_down"
  | "not_started";

export type Action = "continue" | "relaunch" | "tirion_repair" | "new_session" | "finish" | "stop";

export interface Decision {
  action: Action;
  changes: Record<string, JsonValue>;
  reason: string;
  repairHint: string;
}

/** Name a crash from the end of the training log. */
export function classifyFailure(logTail: string): { signature: string; location?: string } {
  const text = logTail;
  if (/CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED/i.test(text)) return { signature: "oom" };
  if (/bf16|bfloat16/i.test(text) && /(not supported|requires|only supported|Ampere|is not available|cannot be used)/i.test(text)) {
    return { signature: "bf16_unsupported" };
  }
  if (/loss[^\n]{0,40}\bnan\b|\bnan loss|non-finite loss|inf or nan/i.test(text)) return { signature: "divergence" };
  if (/Traceback \(most recent call last\)/.test(text)) {
    const frames = [...text.matchAll(/File "([^"]*\/(?:work|lib)\/[^"]+)", line (\d+)/g)];
    const last = frames.at(-1);
    return { signature: "code_error", ...(last ? { location: `${last[1].replace(/^.*\/(work|lib)\//, "$1/")}:${last[2]}` } : {}) };
  }
  if (/Killed|SIGKILL/.test(text)) return { signature: "killed" };
  return { signature: "unknown" };
}

/** The config keys the recovery engineer may change, with their allowed values. */
export const CONFIG_RULES: Record<string, (value: JsonValue, current: TrainConfig) => boolean> = {
  per_device_train_batch_size: (v, c) => typeof v === "number" && [1, 2, 4, 8, 16].includes(v) && v <= Number(c.per_device_train_batch_size ?? 16),
  gradient_accumulation_steps: (v) => typeof v === "number" && Number.isInteger(v) && v >= 1 && v <= 64,
  learning_rate: (v) => typeof v === "number" && v >= 1e-5 && v <= 1e-3,
  max_seq_len: (v) => typeof v === "number" && Number.isInteger(v) && v >= 128 && v <= 2048,
  bf16: (v) => typeof v === "boolean",
  fp16: (v) => typeof v === "boolean",
  gradient_checkpointing: (v) => typeof v === "boolean"
};

const ALLOWED: Record<WatchStatus, readonly Action[]> = {
  running: ["continue"],
  not_started: ["relaunch", "stop"],
  finished: ["finish"],
  crashed: ["relaunch", "tirion_repair", "stop"],
  stalled: ["relaunch", "stop"],
  session_lost: ["new_session", "stop"],
  step_regression: ["tirion_repair", "stop"],
  eval_regression: ["relaunch", "continue", "stop"],
  budget_exhausted: ["finish"],
  cooling_down: ["continue"]
};

/** The decision the crew falls back to when the triage agent's answer is missing or not allowed. */
export function defaultDecision(status: WatchStatus, signature: string, config: TrainConfig): Decision {
  const keep = (action: Action, reason: string, changes: Record<string, JsonValue> = {}, repairHint = ""): Decision => ({ action, changes, reason, repairHint });
  switch (status) {
    case "running":
    case "cooling_down":
      return keep("continue", status === "running" ? "training is healthy" : "the crew is pausing before it tries again");
    case "finished":
    case "budget_exhausted":
      return keep("finish", status === "finished" ? "training finished" : "night budget spent");
    case "session_lost":
      return keep("new_session", "Colab session is gone; start a new one and resume");
    case "stalled":
    case "not_started":
      return keep("relaunch", "no progress; restart the trainer and resume");
    case "step_regression":
      return keep("tirion_repair", "resume went back to an older checkpoint", {}, "checkpoint selection picked an older checkpoint than the newest one on disk");
    case "eval_regression": {
      const lr = Number(config.learning_rate ?? 2e-4);
      return keep("relaunch", "eval loss rose after its best point; retry with a lower learning rate", { learning_rate: Math.max(1e-5, Math.min(2e-4, lr / 10)) });
    }
    case "crashed":
      if (signature === "bf16_unsupported") return keep("relaunch", "GPU has no bf16; use fp16", { bf16: false, fp16: true });
      if (signature === "oom") {
        const batch = Number(config.per_device_train_batch_size ?? 16);
        const accum = Number(config.gradient_accumulation_steps ?? 1);
        const next = Math.max(1, Math.floor(batch / 2));
        const changes: Record<string, JsonValue> = { per_device_train_batch_size: next, gradient_accumulation_steps: Math.min(64, Math.round((batch * accum) / next)) };
        if (config.max_seq_len === null || config.max_seq_len === undefined) changes.max_seq_len = 512;
        return keep("relaunch", "out of GPU memory; halve the batch and keep the effective batch", changes);
      }
      if (signature === "divergence") return keep("relaunch", "loss went non-finite; lower the learning rate", { learning_rate: 1e-4 });
      if (signature === "code_error") return keep("tirion_repair", "the training code raised an exception", {}, "fix the exception shown in the log");
      return keep("relaunch", "trainer exited unexpectedly; resume from the last checkpoint");
  }
}

/**
 * Check the triage agent's answer against the allowlist. Anything outside it is replaced by the
 * default decision, and the reason says so.
 */
export function validateDecision(raw: string, status: WatchStatus, signature: string, config: TrainConfig): { decision: Decision; accepted: boolean; note: string } {
  const fallback = defaultDecision(status, signature, config);
  const parsed = extractJsonObject(raw);
  if (!parsed) return { decision: fallback, accepted: false, note: "triage answer was not JSON" };
  const action = parsed.action;
  if (typeof action !== "string" || !ALLOWED[status].includes(action as Action)) {
    return { decision: fallback, accepted: false, note: `action "${String(action)}" is not allowed when status is ${status}` };
  }
  const changes: Record<string, JsonValue> = {};
  const rawChanges = parsed.changes;
  if (rawChanges && typeof rawChanges === "object" && !Array.isArray(rawChanges)) {
    for (const [key, value] of Object.entries(rawChanges)) {
      const rule = CONFIG_RULES[key];
      if (!rule || !rule(value, config)) {
        return { decision: fallback, accepted: false, note: `change ${key}=${JSON.stringify(value)} is outside the allowlist` };
      }
      changes[key] = value;
    }
  }
  if (action === "relaunch" && status === "crashed" && signature === "bf16_unsupported" && changes.bf16 !== false) {
    return { decision: fallback, accepted: false, note: "relaunch would keep bf16 on a GPU without bf16" };
  }
  if (action === "relaunch" && status === "crashed" && signature === "oom" && Object.keys(changes).length === 0) {
    return { decision: fallback, accepted: false, note: "relaunch after OOM must reduce memory use" };
  }
  return {
    decision: {
      action: action as Action,
      changes,
      reason: typeof parsed.reason === "string" ? parsed.reason : "",
      repairHint: typeof parsed.repairHint === "string" ? parsed.repairHint : fallback.repairHint
    },
    accepted: true,
    note: "accepted"
  };
}

export function allowedActions(status: WatchStatus): readonly Action[] {
  return ALLOWED[status];
}
