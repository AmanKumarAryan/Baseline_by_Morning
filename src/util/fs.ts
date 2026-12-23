import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

/** Create a directory (and parents) if it does not exist yet. */
export function ensureDir(dir: string): void {
  mkdirSync(dir, { recursive: true });
}

/** Write a JSON file atomically: a crash mid-write leaves the previous file intact. */
export function writeJsonAtomic(file: string, value: unknown): void {
  ensureDir(dirname(file));
  const tmp = `${file}.${process.pid}.tmp`;
  writeFileSync(tmp, `${JSON.stringify(value, null, 2)}\n`);
  renameSync(tmp, file);
}

/** Read and parse a JSON file, or return `undefined` when it is missing or unreadable. */
export function readJsonFile<T>(file: string): T | undefined {
  if (!existsSync(file)) return undefined;
  try {
    return JSON.parse(readFileSync(file, "utf8")) as T;
  } catch {
    return undefined;
  }
}

/** Append one JSON line to a JSONL file, creating parent directories as needed. */
export function appendJsonLine(file: string, record: unknown): void {
  ensureDir(dirname(file));
  appendFileSync(file, `${JSON.stringify(record)}\n`);
}

/** Append a text line to a file, creating parent directories as needed. */
export function appendTextLine(file: string, line: string): void {
  ensureDir(dirname(file));
  appendFileSync(file, `${line}\n`);
}

/** Keep only the last `max` characters of a string (useful for log tails). */
export function truncateTail(text: string, max = 2000): string {
  if (text.length <= max) return text;
  return `…${text.slice(text.length - max + 1)}`;
}

/** Keep only the first `max` characters of a string. */
export function truncateHead(text: string, max = 2000): string {
  if (text.length <= max) return text;
  return `${text.slice(0, max - 1)}…`;
}
