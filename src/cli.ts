import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { execPython, sessionAlive, stopSession } from "./nightwatch/colab.ts";
import { KILL_TRAINER } from "./nightwatch/remote.ts";
import { MISSION_DIR, PROJECT_ROOT, runDir, settings } from "./nightwatch/settings.ts";
import { runProcess } from "./nightwatch/shell.ts";

async function check(label: string, ok: boolean, detail: string): Promise<boolean> {
  console.log(`${ok ? "ok  " : "FAIL"}  ${label}${detail ? ` — ${detail}` : ""}`);
  return ok;
}

async function doctor(): Promise<void> {
  const results: boolean[] = [];
  const tirion = await runProcess(settings.tirionBin, ["--version"], { timeoutMs: 20_000 });
  results.push(await check("Tirion CLI", tirion.code === 0, tirion.stdout.trim() || tirion.stderr.trim()));
  const colab = await runProcess(settings.colabBin, ["version"], { timeoutMs: 20_000 });
  results.push(await check("Colab CLI", colab.code === 0, colab.stdout.trim().split("\n")[0] ?? ""));
  const usage = await runProcess(settings.colabBin, ["usage"], { timeoutMs: 30_000 });
  results.push(await check("Colab account", usage.code === 0, usage.stdout.trim().split("\n")[0] ?? usage.stderr.trim()));
  const python = await runProcess(settings.python, ["--version"], { timeoutMs: 10_000 });
  results.push(await check("Python for contract tests", python.code === 0, python.stdout.trim() || python.stderr.trim()));
  results.push(await check("NVIDIA_API_KEY for the Omega agents", Boolean(process.env.NVIDIA_API_KEY?.trim()), process.env.NVIDIA_API_KEY ? `model ${settings.model}` : "add it to .env"));
  const seeded = existsSync(join(MISSION_DIR, "data", "raw_train.jsonl"));
  results.push(await check("Mission data seeded", seeded, seeded ? "" : "run: npm run seed"));
  console.log(`\nTirion model for the Builder: ${settings.tirionProvider}: ${settings.tirionModels.join(", ")}`);
  console.log(`Colab session: ${settings.colabSession} (${settings.gpu}); budget ${settings.budgetHours} h`);
  if (results.includes(false)) process.exitCode = 1;
}

async function chaos(kind: string | undefined): Promise<void> {
  if (kind === "kill-trainer") {
    console.log(JSON.stringify(await execPython(KILL_TRAINER, {}, 60)));
  } else if (kind === "stop-session") {
    const result = await stopSession();
    console.log(result.stdout || result.stderr);
  } else if (kind === "session-alive") {
    console.log(await sessionAlive());
  } else {
    console.log("Usage: npm run chaos -- kill-trainer | stop-session | session-alive");
    process.exitCode = 1;
  }
}

function report(runId: string | undefined): void {
  if (!runId) {
    console.log("Usage: npm run report -- <runId>");
    process.exitCode = 1;
    return;
  }
  const path = join(runDir(runId), "morning-report.md");
  console.log(existsSync(path) ? readFileSync(path, "utf8") : `No report yet at ${path}`);
}

const [command, ...args] = process.argv.slice(2);
switch (command) {
  case "doctor":
    await doctor();
    break;
  case "chaos":
    await chaos(args[0]);
    break;
  case "report":
    report(args[0]);
    break;
  default:
    console.log(`FineTune NightWatch (${PROJECT_ROOT})
  npm run doctor              check tools, keys and data
  npm run seed                build mission/data and plant the data traps
  npm run studio              open Omega Studio (graph view, reloads on save)
  npm run night               open Omega Studio for the real night (no reload, so Tirion's edits do not restart runs)
  npm run chaos -- kill-trainer | stop-session   pull the plug on the GPU side
  npm run report -- <runId>   print the morning report`);
}
