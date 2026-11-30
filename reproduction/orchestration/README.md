# LangGraph orchestration

This opt-in path preserves Forge's existing Docker isolation and scoring services.
The default `forge.py run` remains the legacy pipeline. Python 3.10+ is required
only for the LangGraph host path; worker images remain unchanged.

## Existing architecture and reused components

`forge.py` delegates to `pipeline.py`. The host prepares neutral PDF/CSV inputs,
optionally designs a forecasting protocol, freezes it, fetches the author ref in
a dedicated container, and dispatches sequential author and paper-only sessions.
Each session has a fresh Codex controller, a network-disabled worker, private IPC,
and an internal network with an allowlisted inference/auth proxy. Only the author
worker mounts the author repository. Neither worker has host credentials/history.

Previously, `run_stage` combined code generation, training, inference replay and
trusted evaluation. This path reuses its worker/controller lifecycle for coding,
then invokes declared smoke and training commands in fresh offline containers.
`evaluate_stage` extracts the existing inference replay and trusted NumPy
MSE/MAE evaluator for reuse by both paths. `configuration.validate_protocol` and
`validate_dataset` still enforce supported experiments; `benchmark.score` still
checks dataset/protocol/split-shape identity, replay and model coverage before
comparison. `Journal`, `seal_run`, existing exports, and the legacy directory
layout are retained. New nested host audit journals are also verified by
`audit.verify_run`.

The existing AutoReproduce adapter's source bundler, completed-response parser,
tool-free controller mode, and proxy are reused for independent structured
protocol/source reviews. The pinned upstream suite remains available separately
through `--benchmark-suite autoreproduce`. No autonomous verifier or report agent
is added.

## Workflow

```mermaid
flowchart TD
    S([START]) --> P
    subgraph P[Planning]
        Plan[Planner: PDF and CSV only] --> PV[Validate schema and dataset]
        PV --> PR[Structured paper review]
        PR -->|approved| Freeze[Freeze canonical protocol and SHA-256]
        PV -->|repair budget remains| Plan
        PR -->|repair budget remains| Plan
    end
    P --> R
    subgraph R[Reference: execution subgraph]
        RA[Author worker] --> RV[Smoke validation and independent source review]
        RV -->|repair budget remains| RA
    end
    R --> I
    subgraph I[Reproduction: same execution subgraph code, fresh state]
        IA[Paper-only worker] --> IV[Smoke validation and independent source review]
        IV -->|repair budget remains| IA
    end
    I --> E
    subgraph E[Evaluation]
        T[Train reference and reproduction in separate offline containers]
        T --> EV[Fresh inference replay and trusted evaluation]
        EV --> C[Compare quantitative results]
    end
    E --> J[Final structured alignment judge]
    J --> Report[Deterministic report]
    P -->|unrecoverable or exhausted| F[Shared failure handler]
    R -->|unrecoverable or exhausted| F
    I -->|unrecoverable or exhausted| F
    E -->|failure| F
    J -->|judge service failure| F
    F --> Report
    Report --> End([END])
```

A failed final alignment judgment is a completed qualitative result, not an
execution failure, and has no route back to implementation. Semantic reviews
use the same four categories: architecture, data/preprocessing,
training/selection, and experimental integrity, each scored 0–4 with a rationale.
Quantitative results remain separate.

Readiness and final source reviews share one methodological evidence policy:
material architecture choices need source locations and paper evidence, candidate
documentation is checked as a claim, and simplified parameter counts alone do
not establish bias-free layers. Ambiguous paper details must be identified as
assumptions rather than resolved using an unavailable author implementation.
The final review remains independent. Reports compare its approval and category
scores with the final-attempt reproduction readiness review in
`review_consistency`, preserving both rationales for changed scores. Markdown
reports flag differences; missing reviews are marked unavailable. This exposes
reviewer disagreement without overwriting either judgment or the numerical
results. Shared criteria reduce drift but cannot guarantee LLM agreement.
Workers and both implementation reviews must also preserve explicit paper-defined
hyperparameter selection procedures unless frozen protocol controls override
them. An unspecified search grid can be a documented assumption; it does not
make a fixed hyperparameter a substitute for validation-based search. The chosen
configuration must be saved for inference replay.

## Files

- `state.py`: typed parent/local states, frozen protocol, worker input allowlist,
  repair/time budgets, structured failures.
- `graphs.py`: planning, reusable execution, evaluation and parent StateGraphs;
  conditional routing and shared failure handler.
- `docker_backend.py`: existing Docker/Codex service adapters and text-only reviews.
- `runner.py`: production integration, backend registry, legacy artifact exports.
- `reporting.py`: pure JSON/Markdown reporting, including partial results.
- `mock.py`, `__main__.py`: explicit simulation, never a production fallback.
- `../tests/test_langgraph*.py`: orchestration and adapter contract tests.
- `../requirements-orchestration.txt`: optional host dependency.

## Install and run

From the repository root, using Python 3.10 or newer:

```bash
python3.10 -m venv /tmp/forge-graph-env
/tmp/forge-graph-env/bin/python -m pip install -r reproduction/requirements-orchestration.txt
# Optional NumPy enables the existing trusted-evaluator host tests.
/tmp/forge-graph-env/bin/python -m pip install numpy
```

Cheap complete simulation, requiring no Docker, credentials, paper or GPU:

```bash
PYTHONPATH=reproduction /tmp/forge-graph-env/bin/python -m orchestration \
  --mock --output /tmp/forge-graph-demo
/tmp/forge-graph-env/bin/python -m unittest discover -s reproduction/tests -v
```

The output directory must be new. Mock metrics and scores are explicitly
simulated; they are not benchmark measurements.

Inspect the production plan without executing workers:

```bash
/tmp/forge-graph-env/bin/python forge.py plan \
  --config reproduction/experiment.json --orchestrator langgraph
```

To intentionally start a real experiment (LLM calls and training):

```bash
/tmp/forge-graph-env/bin/python forge.py run \
  --paper papers/paper1/paper1.pdf --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --orchestrator langgraph --planning-repairs 2 --execution-repairs 2 \
  --agent-backend codex --no-export
```

The normal non-root Docker and file-backed Codex ChatGPT login preflight still
applies. Missing images are built as in the legacy path. There is no unrestricted
host execution fallback. `--config` also works; use `stage_timeout_seconds` in a
config to control each command/session timeout. A repair budget counts retries
*after* the first attempt. Budgets are validated (0–20 repairs), and LangGraph's
recursion limit is sized to accommodate the configured loops.

`graph-report.json` and `GRAPH-RESULTS.md` contain graph results. Legacy
`benchmark.json`, `comparison.json`, `RESULTS.md`, and canonical author/paper-only
folders remain available for existing export and suite tools. Graph reports
record first/final validation, full validation history, attempt/feedback counts,
stage durations, measured transcript token usage, reference adaptations, artifact
references, failure categories, and any available quantitative results. Missing
resource/token/metric values are null. Review prompts, responses and transcripts
are host audit artifacts. The run is sealed by the existing finalization path.

## Worker contracts and isolation

Workers receive only paper/dataset file identifiers, an immutable protocol
envelope, agent identifier, attempt number and their own validation feedback.
The host maps these identifiers to the existing read-only `/inputs` mount.
Reference configuration and artifacts, source, logs, checkpoints, metrics and
conversations are never projected into reproduction requests. Mode-specific
DockerWorker instances use separate roots, containers, sessions and IPC volumes.
The reference repository is fetched only after protocol approval. Planner and
review controllers have no author-source mount.

The graph coding prompt asks for implementation without full training and adds:

- `training.json`: `smoke_argv` and `train_argv`, both Python argv arrays.
- `smoke-results.json`: produced afresh by the smoke command; finite `loss` and
  `prediction_shape: [positive_batch, protocol_horizon, feature_count]`.
- `training-results.json`: produced afresh by full training; finite `final_loss`.
- Existing `implementation.md`, predictions, checkpoints, and `replay.json`.
- Reference only: `modifications.json`, a list of `{path, category, reason, patch}`;
  categories are `compatibility` or `experimental_validity`. `patch` references
  a regular workspace-relative unified diff; use an empty list if unchanged.

Training and smoke containers mount only their own workspace and neutral inputs;
they cannot import the read-only author checkout. The author worker must copy
needed dependencies into its workspace first. Python argv declarations are
untrusted code and run only inside Docker. Source/checkpoint path validation and
trusted replay/evaluation remain mandatory.

The planner schema intentionally remains the supported neutral forecasting
schema. Architecture/interface explanations and expected artifacts are fixed by
the paper, implementation report and worker contract rather than introducing
free-text fields that could leak source/instructions through a shared protocol.
Non-forecasting tasks and unsupported controls fail explicitly; this change does
not imply arbitrary research-paper support.

## Checkpointing and alternative agents

`build_graph(backend, budgets, checkpointer=...)` accepts a LangGraph saver. Supply
a unique `configurable.thread_id` per experiment. Parent checkpoints contain
orchestration metadata and artifact references; keep them host-only. Planning
and execution subgraphs use `checkpointer=False`, so their private state never
inherits the parent saver. The explicit wrapper projection follows the
[LangGraph guidance for different parent/subgraph schemas](https://docs.langchain.com/oss/python/langgraph/use-subgraphs).

For an in-process alternative backend, call
`runner.register_backend('name', factory)` before invoking the CLI or runner.
The factory accepts the same arguments as `DockerBackend`, supplies `worker(mode)`
with `execute`, `validate`, and independent `review` methods, and implements the
planning, freezing, training, evaluation, comparison, judging, event, details and
report methods used in `graphs.py`. This avoids depending on a particular agent
framework. Codex is the only bundled production backend; model choice remains
`--model`. Backends must preserve the Docker isolation contract; registration is
trusted host code, never agent-provided code. No autonomous agent framework is
required alongside LangGraph.

## Limits and verification scope

Git-trackable snapshots of generated source, protocols, graph reports, metrics
and verification provenance are available for
[paper1](../../papers/paper1/langgraph/committed/paper1-langgraph-20261126-review-consistency/README.md),
[paper2](../../papers/paper2/langgraph/committed/paper2-langgraph-20261126-alignment-retry/README.md), and
[paper3](../../papers/paper3/langgraph/committed/paper3-langgraph-20261126-review-consistency/README.md).
The full run archives remain ignored; the snapshots have their own audit seals.

- Live verification on November 26, 2026 passed numerical comparison, fresh
  prediction replay, and final alignment for papers 1, 2 and 3. Readiness and
  final approval/category scores agreed in all three final reports. All 68 host
  tests passed with `RUN_DOCKER_TESTS=1`, including real Docker isolation.
  Artifacts under `papers/paperN/langgraph/runs/` are:
  - Paper1: `paper1-langgraph-20261126-review-consistency` (largest metric gap
    1.925%, no repairs, 778 sealed files).
  - Paper2: `paper2-langgraph-20261126-selection-review` (largest metric gap
    0.647%, one reference repair, 5% tolerance). The final review service failed
    at model capacity after training/replay completed. Its successful review-only
    continuation is `paper2-langgraph-20261126-alignment-retry`; that report
    explicitly links the verified source run and inherits its execution evidence.
    Both seals verified; no original artifacts were modified or retrained.
  - Paper3: `paper3-langgraph-20261126-review-consistency` (largest metric gap
    0.016%, two reference repairs, 897 sealed files).
  An earlier paper2 attempt exposed disagreement about fixed versus
  validation-selected cutoff frequencies. Worker instructions and the common
  review policy were tightened before its rerun. Paper1's reviewers explicitly
  treated learned bias terms as ambiguous in the supplied paper, qualifying the
  earlier rejection described below. These results verify these configurations;
  they do not establish universal reviewer agreement or paper fidelity.
- A live paper1 Docker/Codex/CPU-training run completed on November 25, 2026:
  `papers/paper1/langgraph/runs/paper1-langgraph-20261125-r3/`. Both implementations
  passed fresh replay for all three models; all six MSE/MAE comparisons were
  within the 5% tolerance. The final qualitative judge rejected omitted learned
  bias terms despite numerical agreement. The 778-file audit seal verified.
  The final run took about 350 seconds and needed no repairs. Earlier diagnostic
  attempts remain preserved; they exposed and prompted fixes to stage-specific
  review criteria and accumulated feedback for cold-start repairs. This verifies
  this paper/configuration, not all supported configurations. Automated tests
  use real LangGraph with explicit mock services and Docker transport mocks.
- CPU-only runtime, three shared seeds per protocol and forecasting MSE/MAE remain the
  supported experiment scope. Training budgets and seeds are shared protocol
  controls; arbitrary agent code's adherence is assessed through smoke checks,
  source reviews, logs and trusted predictions, not formally proven.
- Smoke and training loss records and reference modification declarations are
  candidate-produced evidence. Finite/shape/schema checks cannot establish that
  an implementation is honest. Modification completeness is reviewed, not
  independently reconstructed from arbitrary copied files.
- Failed smoke or semantic validation can trigger repairs. Full training or
  trusted evaluation failures produce partial reports; they do not open another
  post-evaluation coding loop. Each repair starts a fresh workspace/session and
  receives accumulated standardized feedback from its own earlier attempts,
  making this a cold-start repair policy without dropping prior requirements.
- Host resource consumption is not sampled. Docker resource limits remain in
  force. Unknown measurements and model costs are not inferred.
- Parent checkpoint injection is supported programmatically; the CLI creates
  fresh runs and does not yet offer crash resume. Docker operations are not
  idempotent resume transactions. Worker checkpoints stay disabled.
- Successful final artifacts are copied into canonical legacy locations to keep
  exports compatible, so retained attempts can consume additional disk space.
  Workspaces containing symlinks are retained by reference and skipped for the
  compatibility copy; safe file validation still guards evaluated artifacts.
- Existing offline controller/worker security assumptions still apply. Structured
  LLM reviews improve traceability but do not prove methodological correctness.

Each implementation is trained independently three times using the same ordered
`seeds` list (default: `seed` through `seed + 2`, normally 42–44). The host
provides an active `seed` in each run’s protocol and replays each checkpoint.
Reported MSE/MAE are arithmetic means of the three per-run metrics, never metrics
of averaged predictions. Full per-seed workspaces, inputs, logs, checkpoints and
metrics live under `seed-runs/seed-N`; stage `results/metrics.json` retains the
individual metrics and averages. Any missing/failed repetition fails the stage.
The initial workspace is the source template, not a trained checkpoint archive.
