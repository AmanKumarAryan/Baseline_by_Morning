import { createProviderFromModel, tool, type JsonObject } from "@future-agi/omega-core";
import { morningReporter, nightLead, nightSre } from "./agents.ts";
import { settings } from "./settings.ts";
import { sleep } from "./shell.ts";
import { log } from "./state.ts";
import { cleanRunId } from "./tools.ts";

const AGENTS = { "night-lead": nightLead, "night-sre": nightSre, "morning-reporter": morningReporter } as const;
type AgentId = keyof typeof AGENTS;

const provider = createProviderFromModel(settings.model);

/** One model turn with a hard time limit. */
async function generateOnce(instructions: string, input: string): Promise<string> {
  const call = (provider as unknown as { generate(request: JsonObject): Promise<{ content?: unknown }> }).generate({
    model: settings.model,
    messages: [{ role: "system", content: instructions }, { role: "user", content: input }],
    maxOutputTokens: 2000
  });
  const timeout = new Promise<never>((_, reject) => setTimeout(() => reject(new Error("model timed out after 120 s")), 120_000));
  const result = await Promise.race([call, timeout]);
  const text = typeof result.content === "string" ? result.content.trim() : "";
  if (!text) throw new Error("model returned an empty answer");
  return text;
}

/**
 * Ask one of the crew's agents. A provider outage must not end the night (it ended runs 5, 6 and 7), so this tries
 * 3 times (waits 15 s, 45 s) and then returns MODEL_UNAVAILABLE; the next step falls back to its deterministic rule.
 * A plain tool rather than an agent step, because Studio graphs must be JSON and cannot carry an error handler.
 */
export const askAgent = tool({
  name: "ask_agent",
  description: "Ask a crew agent (night lead, SRE or reporter) on the configured model; returns its answer, or MODEL_UNAVAILABLE after 3 failed tries.",
  inputSchema: { runId: "string", agent: { type: "string", enum: Object.keys(AGENTS) }, input: { type: "string", maxLength: 60000 } },
  annotations: { readOnly: true, idempotent: true },
  execute: async ({ runId, agent, input }) => {
    const spec = AGENTS[agent as AgentId];
    const instructions = (spec as unknown as { spec?: { instructions?: string }; instructions?: string }).spec?.instructions
      ?? (spec as unknown as { instructions?: string }).instructions ?? "";
    let lastError = "";
    for (const [index, wait] of [0, 15_000, 45_000].entries()) {
      if (wait) await sleep(wait);
      try {
        return await generateOnce(instructions, String(input));
      } catch (error) {
        lastError = (error as Error).message.slice(0, 300);
        log(cleanRunId(runId), "agent.model_failed", { agent, attempt: index + 1, error: lastError });
      }
    }
    log(cleanRunId(runId), "agent.fallback", { agent, reason: lastError });
    return "MODEL_UNAVAILABLE";
  }
});
