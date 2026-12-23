import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { truncateTail } from "../util/fs.ts";
import { runProcess, type ProcessResult } from "./shell.ts";
import { PROJECT_ROOT, settings } from "./settings.ts";

const MARK = "@@NIGHTWATCH@@";

export class ColabError extends Error {
  readonly sessionLost: boolean;
  constructor(message: string, sessionLost: boolean) {
    super(message);
    this.name = "ColabError";
    this.sessionLost = sessionLost;
  }
}

function looksLost(result: ProcessResult): boolean {
  const text = `${result.stdout}\n${result.stderr}`.toLowerCase();
  return /session not found|no active session|not found on server|404|no such session|was pruned|unknown session/.test(text);
}

function colab(args: string[], timeoutMs: number): Promise<ProcessResult> {
  return runProcess(settings.colabBin, args, { cwd: PROJECT_ROOT, timeoutMs });
}

/**
 * Run a Python script in the Colab kernel. Values reach the script only through environment
 * variables, never by pasting them into code. The script prints one JSON object between markers.
 */
export async function execPython(script: string, env: Record<string, string> = {}, timeoutSec = 600): Promise<Record<string, unknown>> {
  const dir = mkdtempSync(join(tmpdir(), "nightwatch-"));
  const file = join(dir, "job.py");
  writeFileSync(file, script);
  const args = ["exec", "-s", settings.colabSession, "-f", file, "--timeout", String(timeoutSec)];
  for (const [key, value] of Object.entries(env)) args.push("--env", `${key}=${value}`);
  const result = await colab(args, (timeoutSec + 120) * 1000);
  const start = result.stdout.lastIndexOf(MARK, result.stdout.lastIndexOf(MARK) - 1);
  const end = result.stdout.lastIndexOf(MARK);
  if (start >= 0 && end > start) {
    return JSON.parse(result.stdout.slice(start + MARK.length, end)) as Record<string, unknown>;
  }
  throw new ColabError(
    `colab exec gave no result (exit ${result.code}${result.timedOut ? ", timed out" : ""}): ${truncateTail(`${result.stdout}\n${result.stderr}`, 1500)}`,
    looksLost(result)
  );
}

export async function sessionAlive(): Promise<boolean> {
  try {
    const out = await execPython(`print("${MARK}" + '{"ok": true}' + "${MARK}")\n`, {}, 60);
    return out.ok === true;
  } catch {
    return false;
  }
}

/**
 * Does the Colab session still exist? Asks the Colab API (`colab status`) instead of running code in
 * the kernel, so a kernel connection that hangs is not mistaken for a lost session.
 */
export async function sessionExists(): Promise<boolean> {
  const result = await colab(["status", "-s", settings.colabSession], 90_000);
  return result.code === 0 && !looksLost(result);
}

/** Read a small remote file without the kernel (file API). Undefined when it is missing or unreadable. */
export async function readRemoteFile(remotePath: string): Promise<string | undefined> {
  const dir = mkdtempSync(join(tmpdir(), "nightwatch-read-"));
  const localPath = join(dir, "file");
  try {
    const result = await colab(["download", "-s", settings.colabSession, remotePath, localPath], 120_000);
    if (result.code !== 0 || !existsSync(localPath)) return undefined;
    return readFileSync(localPath, "utf8");
  } catch {
    return undefined;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

/** List a remote directory without the kernel. Undefined when the listing fails. */
export async function listRemote(remotePath: string): Promise<string[] | undefined> {
  const result = await colab(["ls", "-s", settings.colabSession, remotePath], 120_000);
  if (result.code !== 0) return undefined;
  return result.stdout.split("\n").map((line) => line.trim()).filter(Boolean);
}

export async function createSession(): Promise<ProcessResult> {
  return colab(["new", "-s", settings.colabSession, "--gpu", settings.gpu], 10 * 60_000);
}

export async function stopSession(): Promise<ProcessResult> {
  return colab(["stop", "-s", settings.colabSession], 2 * 60_000);
}

export async function upload(localPath: string, remotePath: string): Promise<void> {
  const result = await colab(["upload", "-s", settings.colabSession, localPath, remotePath], 30 * 60_000);
  if (result.code !== 0) throw new ColabError(`upload of ${localPath} failed: ${truncateTail(result.stderr || result.stdout, 800)}`, looksLost(result));
}

export async function download(remotePath: string, localPath: string): Promise<void> {
  const result = await colab(["download", "-s", settings.colabSession, remotePath, localPath], 30 * 60_000);
  if (result.code !== 0) throw new ColabError(`download of ${remotePath} failed: ${truncateTail(result.stderr || result.stdout, 800)}`, looksLost(result));
}

export { MARK };
