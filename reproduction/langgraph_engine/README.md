# Optional LangGraph engine

This implementation is separate from `reproduction/pipeline.py`. Select it with
`--engine langgraph`; omit the flag or use `--engine legacy` for existing behavior.
The engine has host regression coverage and a Paper 1 CPU validation with three
shared seeds, full fresh replay, result review, and alignment scoring. It remains
experimental; this is not validation of every paper in the catalog. Unsupported
task adapters and missing assets are still reported explicitly. See
[FIX-002](../../FIXES.md#fix-002--new-engine-review-scope-seed-execution-and-training-evidence)
for causes, changes, tests and the numerical/review archive references.

## Setup — perform when ready

The legacy engine needs no new host dependencies. The new engine requires Python
3.10+ and a separate host environment. Create a
separate environment and install the optional requirements:

```bash
python3 -m venv .venv-langgraph
.venv-langgraph/bin/python -m pip install -r reproduction/langgraph_engine/requirements.txt
```

No model-weight training is involved in setup. The graph uses the existing Codex
ChatGPT login through isolated controllers. Docker must be running. For reproducible campaigns, specify `--model` explicitly. Reproduction and
standalone evaluation also accept the same default model behavior as legacy, so
changing only `--engine` is sufficient. An omitted model is recorded as an
unresolved Codex default, not falsely identified as a fixed model. Replace
`YOUR_CODEX_MODEL` below with a model available to that login. The requirements use
bounded major-version ranges; actual installed package versions are retained in
run provenance. Use a frozen environment/lockfile for a benchmark campaign.

## Same inputs; switch the engine

Planning first identifies the paper's primary contribution and comparison
methods, including whether each estimator is closed-form or iterative. Each
selected model must map to that paper-grounded catalog. Default plans must
include a primary target; an explicitly supplied protocol may request comparison
models. Host checks reject missing mappings and changed fitting algorithms
before implementation, and protocol review independently checks the paper's
central target. Schema guidance contains no preset model or optimizer default.
OLS and Ridge use the existing solver-evidence path rather than simulated epochs.
These checks reduce target-selection failures; they do not establish scientific
correctness for every paper. See [FIX-004](../../FIXES.md#fix-004--validate-the-selected-research-target-before-implementation).

Existing workflow:

```bash
python3 forge.py run --engine legacy \
  --paper papers/point-forecasting/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear \
  --experiment paper1.4 \
  --benchmark-suite autoreproduce
```

New workflow, **when intentionally ready to execute**:

```bash
.venv-langgraph/bin/python forge.py run --engine langgraph \
  --paper papers/point-forecasting/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear \
  --experiment paper1.4 \
  --model YOUR_CODEX_MODEL \
  --phase development \
  --benchmark-suite autoreproduce
```

Use `plan` instead of `run` to inspect configuration without invoking an LLM,
Docker image build, training, or evaluation. The command does not establish
runtime readiness or task support. Use `--protocol` for common controls,
`--release` for a reviewed checks release, `--budgets` for a complete budget JSON,
`--mode controlled|published`, and `--phase development|validation|heldout`.
Published mode rejects unresolved/assumed settings; its target experiment still
requires evidence and independent review. A completed run is not a guarantee of
reproducing the printed number.

## Graph A: reproduction

```mermaid
%%{init: {"flowchart": {"curve": "linear"}}}%%
flowchart TB
    U[Paper Understanding] --> P[Experiment Design]
    P --> V[Protocol Verifier]
    V --> D{Verdict and budget}
    D -->|Repair| P
    D -->|Pass| F[Freeze contract and paper rubric]
    D -->|Unsupported or exhausted| X[Record failure]
    F --> A[Author subgraph]
    A --> G[Independent subgraph]
    G --> B{Both branches accepted?}
    B -->|Yes| T[Sealed streaming inference and fresh replay]
    B -->|No| X
    T --> M[Trusted metrics and Result Verifier]
    M --> J[Optional tool-free alignment]
    J --> R[Report and export]
```

Each branch is its own StateGraph:

```text
Implement → Verify → conditional route → lock source → train → training verifier
    ↑          │                                         │
    └─ bounded branch-local repair ───────────────────────┘
```

The first version runs author and generated subgraphs sequentially to avoid
concurrent credential refresh and preserve predictable budgets. Contexts, mounts,
workspaces and session histories remain separate; the independent branch does
not receive author artifacts or reference-derived feedback. Verifier unknowns
produce inconclusive outcomes; they cannot override hard schema/coverage checks.

### Data and execution boundary

- Understanding/planning receive the PDF and dataset metadata (headers, counts,
  initial timestamps), not full values or test distribution summaries.
- Development and agent-free training get only rows before `validation_end`.
- Agent steps use bounded `offline.exec` calls inside network-disabled workers.
- Source hashes, method settings, common protocol and five paper-derived rubric
  criteria are frozen before reference fetching and implementation.
- Final training uses locked source in fresh offline containers. Checkpoint and
  per-epoch declarations are checked, then separately reviewed against launch logs.
- Training evidence is still untrusted instrumentation: optimizer internals are
  not independently attested. Verifier judgments are evidence, not formal proofs.
- After test exposure, the graph has no edge back to development.
- Prediction containers receive one chronological standardized input window over
  stdin, commit one output, then receive the next. They never mount the full CSV,
  future-window arrays or test targets. Past observed windows may be retained.
- Two fresh inference sessions must agree; the trusted evaluator independently
  reconstructs targets/scaling, validates coverage and computes MSE/MAE.
- AutoReproduce uses the pinned upstream prompt constructors and this run's frozen
  rubric, not retrospective criterion extraction. Judge sessions have no tools.
  These are custom-task results, not official ReproduceBench leaderboard scores.

### Generated-code interface

See `prompts/implement.md` for the complete contract. Required development outputs:
`blueprint.json`, source, `README.md`, `implementation.md`; author adaptations also
produce `adaptation.patch`. Blueprint declares source files, per-model training
argv, streaming-inference argv and checkpoint/source snapshot files.

Training reads `/inputs/dataset.csv`, `/inputs/protocol.json`, and
`/inputs/contract.json`, saves checkpoints plus `training-evidence.json`, and never
expects test rows. Streaming prediction reads `{model, window}` per stdin line and
writes exactly `{prediction}` per stdout line. Window shape is `[lookback,features]`;
output shape is `[horizon,features]` in standardized units. Logs go to stderr.
Inference runs from a read-only checkpoint/source snapshot with no `/inputs`.
This interface differs from the legacy batch-prediction interface.

For OLS/Ridge fits, `training-evidence.json` records the active seed, checkpoint,
validation MSE and a nonempty description of the actual solver. The description
may include the library, algorithm and regularization; it need not equal the
protocol optimizer label. The matching solver stdout record must agree with the
evidence and actual window counts. Source review checks fitting-method fidelity.
See [FIX-005](../../FIXES.md#fix-005--treat-solver-provenance-as-a-description-not-an-optimizer-enum).

## Persistence, outputs and recovery

New attempts default to `lg-<timestamp>-<id>` within the same experiment's `runs/`.
They record `engine: langgraph`. Do not reuse legacy run IDs. Artifacts include
contracts, branch reviews/source locks, source and checkpoint snapshots, two final
inference passes, trusted metrics, optional alignment, reports and audit seals.
Curated text exports are saved under `committed/<run-id>/` unless `--no-export`.
No command automatically commits or pushes Git changes.

SQLite checkpoints live in `<experiment>/graph-state/`, outside the final audit
seal. Graph state contains artifact references and typed outcomes, never shared
agent messages or credentials. Agent inputs are built explicitly per role.

Resume an interrupted attempt with the identical input/model/mode/phase/budget/
release flags and `--resume PATH_TO_LG_RUN`. Completed/failed finalized attempts
are immutable. Source, inputs and release fingerprints must match. Agent and
training service completion records are checked before reuse. Interrupted agent
sessions consume their recorded tool/time budgets; they do not reset allowance.
An interrupted final inference can repeat on unchanged source, never route to
implementation. Hard process termination may require cleanup of owned Docker
containers before resuming; inspect the recorded Docker command IDs.

```bash
python3 forge.py verify --engine langgraph --run-dir PATH_TO_LG_RUN
python3 forge.py export --engine langgraph --run-dir PATH_TO_LG_RUN
```

Standalone frozen-rubric evaluation:

```bash
.venv-langgraph/bin/python forge.py benchmark --engine langgraph \
  --run-dir PATH_TO_LG_RUN --model YOUR_CODEX_MODEL
```

It creates a separate sealed evaluation, leaving the original run unchanged.
Legacy `benchmark` and `export` should be used only for legacy runs; select the
matching engine for each archive.

## Graph B: development-only improvement

Copy and edit `campaign.example.json`. Paths are relative to the campaign file.
Replace its placeholder with actual **LangGraph development** runs; legacy runs
and validation/held-out runs are rejected as improvement evidence. Assign honest
method-family labels and use disjoint development/transfer-validation families.
Paper-hash overlap is rejected. Family labels are user supplied, not an automated
proof of independence. Transfer-validation is repeated development evidence, not
an untouched final test.

```bash
.venv-langgraph/bin/python forge.py improve --engine langgraph \
  --campaign PATH_TO_CAMPAIGN.json --model YOUR_CODEX_MODEL
```

This command **will invoke agents and train/evaluate paired runs when executed**.
It has not been executed during implementation.

Workflow: failure analysis → generalization proposal → change verifier → paired
baseline/candidate validation → evaluation analysis → conditional release/reject.
Rejected repairable proposals loop within `proposal_attempts`. Only three sets of
check instructions can change: planner, implementation and review checks. Changes
to executable code, tool access, budgets or evaluators are rejected by schema.
Missing adapters require separate independently reviewed implementation.

Paired runs share the baseline's frozen contract and rubric, selected model,
budgets, data and trusted evaluator. Candidate runs must complete every case,
regress on no per-case mean absolute metric gap, meet the campaign's average gap
improvement threshold, and stay within its time-ratio limit. Acceptance is
computed by trusted code; an analysis agent cannot override it. This first gate
measures numerical/operational improvement, not proven semantic improvement.
Planner quality requires separate evaluation because paired runs hold contracts
fixed. Wall times include infrastructure overhead and need calibrated limits.

Accepted releases are immutable JSON artifacts with development provenance.
Pass their `release.json` with `--release` only for future reproduction runs.
No running graph silently adopts a candidate. Improving orchestration does not
fine-tune model weights. No official held-out campaign is launched automatically.

## Module map

| File | Responsibility |
|---|---|
| `cli.py` | Opt-in commands and flag parsing |
| `workflow.py` | Reproduction StateGraph and branch subgraphs |
| `improvement.py` | Development improvement StateGraph and paired acceptance |
| `contracts.py` | Typed contracts, review verdicts, adapter registry and releases |
| `services.py` | Docker agents, snapshots, training and streaming inference |
| `controller.py`, `tool_bridge.py` | Fresh Codex sessions and bounded MCP calls |
| `alignment.py` | Pinned upstream evaluator integration with frozen criteria |
| `runner.py` | SQLite persistence, immutable results, exports and recovery |
| `prompts/`, `releases/` | Versioned role instructions and baseline checks |

## Reliability and repeated-seed execution

The host now trains every model once for each of the three shared protocol seeds
in isolated workspaces. Training reads the active `protocol.seed`; candidate code
must not loop over `protocol.seeds`. Every training-evidence model entry records
its seed. Closed-form OLS/Ridge solvers record solver/validation evidence instead
of artificial optimizer epochs. Each seed has its own checkpoint snapshot and two
fresh streaming inference passes. Results are the arithmetic means of independently
recomputed per-seed MSE/MAE; no prediction ensembling or partial-seed averages.
Per-seed training lives under `branches/<branch>/training-N/seed-S/`; trusted
metrics live under `results/<branch>/seed-S/metrics.json`, with the combined record
at `results/<branch>/metrics.json`.

Contracts classify architecture details in `method_settings.paper_choices` as
explicit, assumption, unspecified or not_applicable, with evidence. Unspecified
choices cannot impose values. Parameter-count shorthand is not proof that biases
are absent. For unspecified details the author branch preserves author defaults
and independent code documents framework defaults; differences remain visible to
alignment review. Directly evidenced paper requirements still apply.

Review requests identify their stage. Protocol review does not demand nonexistent
source/checkpoints; implementation review does not demand full training results.
Reviewers receive the host execution contract and read-only evaluator source,
without test data, so host metrics/seed orchestration are not incorrectly demanded
from candidate implementations. Unknowns and findings survive in failure reports;
inconclusive and unsupported outcomes remain distinct. Alignment reports include
judge explanations and detailed reasoning links.

Regression tests exercise both branches, all seeds, fresh replay, real trusted
metric computation, stage-specific evidence, evidence classifications and failure
reasons with synthetic data and mocked Docker transport. These checks do not
establish successful reproduction for every paper or provide missing task adapters.

### Recheck a result-review-only stop

For a sealed `inconclusive` run whose author/generated branches were accepted and
whose full numerical evaluation completed, re-review the existing evidence with:

```bash
.venv-langgraph/bin/python forge.py recheck --engine langgraph --run-dir PATH_TO_RUN
```

This creates a new run archive referencing the verified original seal. It
recomputes the comparison from recorded per-seed metrics, supplies result-review
provenance and prior attestations, and can finish alignment/export. It does not
retrain, rerun inference, read protected observations or send post-test findings
to implementation agents. Source/training failures cannot use this command.
The original archive remains unchanged. Result review concerns numerical records
and provenance; architectural judgments remain in their earlier reviews and
final alignment, rather than being reopened as a numerical-record gate.

Runtime images are pinned to recorded IDs. Resuming requires those exact images;
a mutable tag being rebuilt by another run cannot silently swap the environment.
A separate result-only recheck records its review images independently while
retaining the original training/inference image IDs in provenance. Preflight also
checks SQLite checkpoint support, rather than checking only LangGraph and NumPy.

Alignment scoring keeps the four-category `/25` code rubric separate from the
five-criterion `/20` paper/mixed rubric. Invalid score formats receive bounded
text-only retries; valid partial scores and attempted responses are retained if
an assessment still fails. No score rescaling or post-test model feedback occurs.

## Author-reference and paper-only fidelity

A shared numerical protocol does not require author code and paper text to be
identical. The author branch preserves the actual requested repository model
under shared dataset, dimensions, training controls, selection and seeds. The
independent branch implements the paper, with no author-specific feedback.

`paper_choices` describe the paper-only method. Each explicit choice now requires
`support: {"page": 5, "quote": "literal supporting text"}` using one-based PDF
pages. Trusted runtime extraction checks the quotation against the input PDF;
semantic review checks that it supports the claimed operation. Conceptual claims
must not be promoted to precise tensor/index rules without evidence.

A faithful reference can pass while reporting `paper_discrepancies` with both
paper and original-source evidence. This does not certify paper fidelity or
excuse changes to the original author model. Blocking findings still cover
changed reference computations, shared-control violations, wrong models and
missing required assets. Paper-only deviations remain subject to paper review.
The host reserves nonblocking discrepancy records to author-reference reviews
and final result summaries;
paper-only and protocol reviewers must report violations as blocking findings.
Training reviewers receive source-approval receipts linking the reviewed source
inventory to the locked source executed for every seed. The original repository
and adaptation record are supplied only to author-reference reviewers.

Differences are retained in numerical comparison metadata, verified records,
human-readable results and final code/mixed alignment assessment. Reference
findings never enter independent implementation inputs. A numerical mismatch is
a valid experimental outcome, not an execution failure. Older sealed archives
keep their original evidence schema and judgments.
