import { join } from "node:path";
import { appendJsonLine, appendTextLine, ensureDir, truncateHead } from "./util/fs.ts";

export type LogFields = Record<string, unknown>;

/** Shift directory that holds the human-readable and JSONL run logs. */
export function shiftRunDir(runsDir: string, shiftId: string): string {
  return join(runsDir, shiftId);
}

/**
 * Writes every event twice: a structured JSON line for tools, and a compact
 * human line so the morning log reads like a night-shift diary.
 */
export class ShiftLogger {
  readonly runDir: string;
  readonly jsonlPath: string;
  readonly textPath: string;
  readonly shiftId: string;
  private readonly now: () => Date;

  constructor(shiftId: string, runsDir: string, now: () => Date = () => new Date()) {
    this.shiftId = shiftId;
    this.now = now;
    this.runDir = shiftRunDir(runsDir, shiftId);
    this.jsonlPath = join(this.runDir, "agent.log.jsonl");
    this.textPath = join(this.runDir, "agent.log");
    ensureDir(this.runDir);
  }

  log(event: string, fields: LogFields = {}): void {
    const timestamp = this.now().toISOString();
    appendJsonLine(this.jsonlPath, { ts: timestamp, shiftId: this.shiftId, event, ...fields });
    appendTextLine(this.textPath, `${timestamp}  ${event.padEnd(20)} ${formatFields(fields)}`.trimEnd());
  }
}

/** Render log fields as one short human-readable line. */
export function formatFields(fields: LogFields): string {
  return Object.entries(fields)
    .filter(([, value]) => value !== undefined && value !== null && value !== "")
    .map(([key, value]) => {
      if (typeof value === "string") return `${key}=${truncateHead(value.replace(/\s+/g, " "), 240)}`;
      if (typeof value === "number" || typeof value === "boolean") return `${key}=${String(value)}`;
      return `${key}=${truncateHead(JSON.stringify(value), 240)}`;
    })
    .join(" ");
}
