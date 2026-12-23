# Baseline by Morning: Agent Workflow

> Superseded by [nightwatch-design.md](nightwatch-design.md). Kept as the record of the customer-churn prototype.

## Product

**Baseline by Morning** is an overnight ML-engineering crew. Given a tabular dataset and a small task configuration, it profiles the data, trains a bounded set of reproducible CPU baseline models, evaluates them, and prepares a morning report with model artifacts and clear next steps.

The product does **not** autonomously deploy a model, retrain a production system, or modify a dataset. It only creates local experiment artifacts and recommendations.

## User input

Before leaving for the night, an ML engineer supplies:

- a CSV or Parquet dataset;
- the target column name;
- task type: `classification` or `regression`;
- optional ID or excluded columns;
- a fixed experiment budget, seed, and output directory.

## Success output

By morning, the run directory contains:

- `data-profile.json` — quality and schema findings;
- `experiment-plan.json` — selected candidates and constraints;
- `experiments.json` — metrics for each completed candidate;
- `artifacts/` — serialized winning model and preprocessing pipeline;
- `morning-report.md` — concise human report;
- `agent.log` and `agent.log.jsonl` — timestamped unattended-run evidence;
- durable checkpoint state that allows an interrupted run to continue.

## Agent crew

### 1. Intake and Data Guardian

**Purpose:** validate data before any model uses it.

**Deterministic work:**

- load the input file;
- identify row and column counts, data types, missingness, duplicate rows, and constant columns;
- validate the requested target column;
- calculate class balance for classification tasks;
- write a profile artifact.

**Decision boundary:** blocks the run only for unusable input, such as a missing target, fewer than two target classes, or no usable feature columns.

### 2. Experiment Planner

**Purpose:** convert the profile into a constrained, reproducible experiment queue.

**Initial candidate set:**

- classification: `DummyClassifier`, Logistic Regression, Random Forest;
- regression: `DummyRegressor`, Ridge Regression, Random Forest Regressor.

**Rules:**

- use a fixed random seed;
- use train/validation splits or cross-validation appropriate to the task;
- cap candidate count and CPU work;
- record every selection and rejection;
- never choose models outside the approved local template set during the first version.

The NVIDIA NIM-backed reasoning agent explains the plan in plain language, but deterministic policy validates the final queue.

### 3. Training Runner

**Purpose:** execute one queued experiment at a time.

**Responsibilities:**

- build preprocessing from approved templates;
- train locally using scikit-learn;
- persist each candidate's status before and after execution;
- record duration, configuration, metrics, warnings, and artifact paths;
- skip completed experiments after a restart.

### 4. Evaluator

**Purpose:** identify the best baseline and evidence that it is trustworthy.

**Classification metrics:** macro F1, weighted F1, ROC-AUC where valid, confusion matrix.

**Regression metrics:** MAE, RMSE, and R².

**Checks:**

- compare each model to its dummy baseline;
- flag extreme train/validation gaps;
- flag class imbalance or insufficient validation support;
- select the winner by a documented primary metric.

### 5. Tirion Repair and Verification Agent

**Purpose:** make Tirion central to the Night Shift submission without granting uncontrolled model-code generation.

If the crew finds a supported project defect, such as a broken metrics parser, invalid template configuration, or failed project test, Omega creates a narrow repair brief for Tirion. Tirion makes a local change, runs project tests, and reports the diff. The verifier accepts the repair only after checks pass.

This agent does not alter user datasets, submit work to Kaggle, deploy models, push commits, or access external repositories during unattended runs.

### 6. Morning Reporter

**Purpose:** turn the structured evidence into a concise handover.

The report includes:

1. dataset health findings;
2. models completed, skipped, and failed;
3. winning baseline and evaluation metrics;
4. warnings and recommended next actions;
5. artifact locations;
6. a short incident section that honestly lists failures or incomplete work.

## Omega workflow and durable state

```text
input
  -> profile-data
  -> plan-experiments
  -> train-next-experiment (repeat until queue is complete)
  -> evaluate-results
  -> optional-tirion-repair
  -> verify-repair
  -> write-morning-report
  -> complete
```

Each stage writes a durable checkpoint. Each experiment has a stable ID and status: `queued`, `running`, `succeeded`, `failed`, or `skipped`.

### Pull-the-plug demo

1. Start an experiment queue.
2. Stop the program while a selected experiment is `running`.
3. Restart with the same run ID.
4. Omega loads the checkpoint.
5. Completed experiments remain completed; the interrupted experiment is safely retried or marked for review according to its journal result.
6. The final report includes the interruption and recovery event.

## Six-hour run plan

The meaningful model-training work may finish sooner than six hours. To meet the Night Shift run requirement honestly, the run remains autonomous and performs scheduled checks:

- periodic run heartbeats;
- artifact integrity checks;
- bounded retry/backoff for failed experiments;
- repeated report snapshots;
- optional scheduled scans for a newly placed input dataset.

Every event is timestamped in `runs/<run-id>/agent.log` and `agent.log.jsonl`.

## Tool responsibilities

| Tool | Role |
|---|---|
| Omega | Agent orchestration, durable workflow state, tool journal, restart/resume. |
| NVIDIA NIM | Reasoning and narrative planning/reporting model for Omega agents. |
| Tirion + Google Gemini | Main coding agent used to build the project and safely repair scoped project defects in the workflow. |
| SonarQube Cloud | Quality gate for this project's codebase; repair work is accepted only when applicable checks pass. |
| scikit-learn | Local CPU-only baseline models and preprocessing. |

## Explicit non-goals for the first version

- neural-network or LLM training;
- GPU or cloud training orchestration;
- web scraping or automatic dataset acquisition;
- automatic Kaggle submission;
- production deployment;
- automatic GitHub pushes or pull requests.

## Dataset decision criteria

The first demo dataset must be:

- tabular;
- small enough for CPU training in minutes;
- legally usable and reproducible;
- easy for an audience to understand;
- rich enough to show data-quality findings;
- suitable for classification or regression with a clear metric.
