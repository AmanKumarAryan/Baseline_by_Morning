import {
  createOmega, createProviderFromModel, defineWorkflow, inputStep, outputStep, toolStep, workflowEdge, workflowLoopEdge
} from "@future-agi/omega-core";
import { ALL_AGENTS } from "./agents.ts";
import { askAgent } from "./ask.ts";
import { settings } from "./settings.ts";
import { ALL_TOOLS } from "./tools.ts";

const RUN = { runId: "{{input.runId}}" };
const minutes = (n: number) => ({ timeoutMs: n * 60_000 });

/**
 * FineTune NightWatch: the overnight crew as one Omega graph.
 *
 *  intake → night lead → plan → [Tirion builds data gate ⇄ contract tests] → data gate
 *  → [Tirion builds trainer ⇄ contract tests] → GPU preflight → launch
 *  → [watch → SRE triage → recovery] (loop until done) → evaluate → facts → reporter → report
 *
 * Every step's output is checkpointed, so a killed controller continues from the last finished step.
 * Crew facts (attempts, incidents, config changes) live in runs/<runId>/crew-state.json; each tool
 * reads it first, so a repeated step does not repeat finished work.
 */
export const nightwatch = defineWorkflow({
  id: "finetune-nightwatch",
  name: "FineTune NightWatch",
  description: "Overnight crew that builds, runs, watches and repairs a QLoRA fine-tune on a Colab GPU, then writes a morning report.",
  version: "1",
  steps: [
    inputStep("input"),
    toolStep("intake", "mission_intake", { label: "Mission intake", arguments: RUN }),
    toolStep("night_lead", "ask_agent", { label: "Night lead plans the night (agent)", arguments: { ...RUN, agent: "night-lead", input: "Intake facts:\n{{nodes.intake.content.brief}}" }, config: minutes(5) }),
    toolStep("record_plan", "record_plan", { label: "Record plan", arguments: { ...RUN, plan: "{{nodes.night_lead.content}}" } }),

    toolStep("build_data_gate", "tirion_build", { label: "Tirion writes data_gate.py", arguments: { ...RUN, stage: "data_gate" }, config: minutes(20) }),
    toolStep("test_data_gate", "contract_tests", { label: "Contract tests: data gate", arguments: { ...RUN, stage: "data_gate" }, config: minutes(6) }),
    toolStep("data_gate", "data_gate", { label: "Data gatekeeper cleans the data", arguments: RUN, config: minutes(11) }),

    toolStep("build_trainer", "tirion_build", { label: "Tirion writes train/evaluate/heartbeat", arguments: { ...RUN, stage: "trainer" }, config: minutes(20) }),
    toolStep("test_trainer", "contract_tests", { label: "Contract tests: trainer", arguments: { ...RUN, stage: "trainer" }, config: minutes(6) }),

    toolStep("preflight", "gpu_preflight", { label: "GPU preflight on Colab", arguments: RUN, config: minutes(45) }),
    toolStep("launch", "launch_training", { label: "Launch training", arguments: RUN, config: minutes(5) }),

    toolStep("watch", "watch_training", { label: "SRE watches training", arguments: RUN, config: minutes(settings.watchWindowMin + 25) }),
    toolStep("triage", "ask_agent", { label: "Night SRE decides (agent)", arguments: { ...RUN, agent: "night-sre", input: "Watch report:\n{{nodes.watch.content.brief}}" }, config: minutes(5) }),
    toolStep("recover", "recovery_act", { label: "Recovery engineer acts", arguments: { ...RUN, decision: "{{nodes.triage.content}}" }, config: minutes(60) }),

    toolStep("evaluate", "evaluate_checkpoints", { label: "Evaluation judge scores checkpoints", arguments: RUN, config: minutes(240) }),
    toolStep("facts", "night_facts", { label: "Collect the night's facts", arguments: RUN }),
    toolStep("reporter", "ask_agent", { label: "Morning reporter writes (agent)", arguments: { ...RUN, agent: "morning-reporter", input: "Fact sheet:\n{{nodes.facts.content.brief}}" }, config: minutes(5) }),
    toolStep("publish", "publish_report", { label: "Publish morning report", arguments: { ...RUN, report: "{{nodes.reporter.content}}" } }),
    outputStep("final", { inputFrom: "nodes.publish.content" })
  ],
  edges: [
    workflowEdge("input", "intake"),
    workflowEdge("intake", "night_lead"),
    workflowEdge("night_lead", "record_plan"),
    workflowEdge("record_plan", "build_data_gate"),
    workflowEdge("build_data_gate", "test_data_gate"),
    workflowLoopEdge("test_data_gate", "build_data_gate", { label: "tests fail: back to Tirion", until: { path: "output.content.passed", equals: true }, maxPasses: 3 }),
    workflowEdge("test_data_gate", "data_gate", { kind: "fallback", label: "tests pass (or 3 tries used)" }),
    workflowEdge("data_gate", "build_trainer"),
    workflowEdge("build_trainer", "test_trainer"),
    workflowLoopEdge("test_trainer", "build_trainer", { label: "tests fail: back to Tirion", until: { path: "output.content.passed", equals: true }, maxPasses: 3 }),
    workflowEdge("test_trainer", "preflight", { kind: "fallback", label: "tests pass (or 3 tries used)" }),
    workflowEdge("preflight", "launch"),
    workflowEdge("launch", "watch"),
    workflowEdge("watch", "triage"),
    workflowEdge("triage", "recover"),
    workflowLoopEdge("recover", "watch", { label: "keep watching", until: { path: "output.content.done", equals: true }, maxPasses: 400 }),
    workflowEdge("recover", "evaluate", { kind: "fallback", label: "night is done" }),
    workflowEdge("evaluate", "facts"),
    workflowEdge("facts", "reporter"),
    workflowEdge("reporter", "publish"),
    workflowEdge("publish", "final")
  ]
});

/** The app Studio and the CLI run the workflow with: NVIDIA NIM for the agents, the crew's tools. */
export const app = createOmega({
  providers: [createProviderFromModel(settings.model)],
  tools: [...ALL_TOOLS, askAgent],
  agents: ALL_AGENTS
});

export const inputSchema = {
  type: "object",
  properties: { runId: { type: "string", pattern: "^[A-Za-z0-9._-]+$", description: "Name for tonight's run; reuse it to continue a run." } },
  required: ["runId"],
  additionalProperties: false
};
