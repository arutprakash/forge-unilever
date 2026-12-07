# Forge: paper-to-code reproduction

Forge compares an author's implementation with independently generated code from
a research paper. Give it a PDF, a forecasting CSV, and the author's GitHub URL.
It prepares a shared experiment, runs both implementations in isolated Docker
containers, replays their saved checkpoints, and compares independently computed
metrics. An optional LLM judge evaluates methodological alignment and explains
its scores.

Start with the [default workflow](#run-your-first-paper) or select the
[separate LangGraph engine](#separate-experimental-engine). The
[paper catalog](papers/README.md) lists inputs and commands for 30 papers.
[ETTh1](datasets/ETTh1.csv) is the bundled dataset, and the runtime supports
regular numeric time-series point forecasting. Catalog entries marked
`plan` need additional assets or task support before execution.

## Contents

- [Setup](#setup)
- [Run your first paper](#run-your-first-paper)
- [Run papers 1, 2, and 3](#run-papers-1-2-and-3)
- [Configure the experiment](#configure-the-experiment)
- [Browse archived ETTh1 results](#browse-archived-etth1-results)
- [Find and interpret results](#find-and-interpret-results)
- [Use the LLM alignment judge](#use-the-llm-alignment-judge)
- [Monitor, verify, and export](#monitor-verify-and-export)
- [Choose an engine](#choose-an-engine)
- [Troubleshooting](#troubleshooting)
- [Development and further documentation](#development-and-further-documentation)

## Setup

Run commands from the repository root.

| Requirement | Default pipeline |
|---|---|
| Python | 3.9 or newer |
| Docker | Running Docker Engine or Docker Desktop; run Forge as a non-root user |
| Authentication | Existing file-backed Codex CLI **ChatGPT login** |
| Inputs | Paper PDF, numeric forecasting CSV, public HTTPS GitHub repository |
| Compute | CPU runtime; allow at least 4 GB of Docker memory and space for checkpoints and arrays |

The login must be available at `~/.codex/auth.json`, or under `$CODEX_HOME` when
set. Forge checks for ChatGPT credentials; API-key authentication is not used.
Host access to Docker and the login file is required. Training workers receive
neither credentials nor a Docker socket.

```bash
python3 forge.py preflight
```

Proceed when `ready` is `true`. The default pipeline needs only Python's standard
library on the host. Scientific packages and the pinned Codex CLI are installed
in Docker images, which build automatically when missing. The first build needs
network access and can take considerably longer than subsequent starts.

## Run your first paper

Inspect the configuration first:

```bash
python3 forge.py plan \
  --paper papers/point-forecasting/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --experiment paper1.three-seeds
```

`plan` prints configuration without invoking agents, building images, or training.
For an unfamiliar repository, the actual protocol is designed during `run`.

Start the full run, including the LLM alignment judge:

```bash
python3 -u forge.py run \
  --paper papers/point-forecasting/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --experiment paper1.three-seeds \
  --benchmark-suite autoreproduce
```

Omit `--benchmark-suite autoreproduce` for numerical evaluation only. Add
`--model MODEL_NAME` to select a model available through your Codex login; when
omitted, the controller uses its default. Pin the model and `--author-ref COMMIT`
when comparing experiments across runs.

The default workflow is:

```mermaid
flowchart TD
    A[PDF + CSV + author URL] --> B[Select or design shared protocol]
    B --> C[Validate and freeze controls]
    C --> D[Fetch and pin author repository]
    D --> E[Adapt author code in a fresh session]
    E --> F[Train and replay author code: three seeds]
    F --> G[Generate independent code from paper in a fresh session]
    G --> H[Train and replay generated code: same three seeds]
    H --> I[Compute mean MSE/MAE and compare]
    I --> J{Alignment judge enabled?}
    J -->|yes| K[Paper, code, and mixed reviews with explanations]
    J -->|no| L[Seal results and export]
    K --> L
```

The paper-only session sees the PDF, CSV, and frozen protocol. It cannot access
the author repository, author results, or the author's session history. Coding
workers run offline; controller inference uses an allowlisted network proxy.
The LLM judge runs after implementation and does not feed its findings back into
the default coding workflow. Failed stages are recorded; a comparison requires
both implementations to complete.

## Run papers 1, 2, and 3

These examples use ETTh1 and create a new timestamped attempt under each
experiment. Run them sequentially to keep resource use predictable.

| Paper | Method | Author repository |
|---|---|---|
| 1 | Linear / NLinear / DLinear | `cure-lab/LTSF-Linear` |
| 2 | FITS | `VEWOXIC/FITS` |
| 3 | OLS-Linear | `sir-lab/linear-forecasting` |

```bash
python3 -u forge.py run \
  --paper papers/point-forecasting/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --experiment paper1.three-seeds --benchmark-suite autoreproduce

python3 -u forge.py run \
  --paper papers/point-forecasting/paper2/paper2.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/VEWOXIC/FITS.git \
  --experiment paper2.three-seeds --benchmark-suite autoreproduce

python3 -u forge.py run \
  --paper papers/point-forecasting/paper3/paper3.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/sir-lab/linear-forecasting.git \
  --experiment paper3.three-seeds --benchmark-suite autoreproduce
```

Paper 1 has a built-in DLinear-repository preset. Without `--protocol`, papers 2
and 3 use a fresh PDF-only protocol-design session. For comparisons that require
fixed controls, supply the same reviewed protocol on subsequent attempts.

## Configure the experiment

The frozen protocol controls model names, feature order, lookback, horizon,
chronological splits, standardization, training, seeds, and evaluation.
Explicit protocol settings take precedence over the paper's experimental
settings; implementation reports should identify other assumptions.

To start from the DLinear example, extract its protocol object:

```bash
python3 - <<'PY'
import json
from pathlib import Path
preset = json.loads(Path('reproduction/presets/dlinear-etth1.json').read_text())
Path('protocol.json').write_text(json.dumps(preset['protocol'], indent=2) + '\n')
PY
```

Edit `protocol.json` for the intended method and dataset, then add
`--protocol protocol.json` to your `plan` or `run` command. This file contains the
protocol object, rather than the surrounding preset metadata. The schema is
validated in [configuration.py](reproduction/configuration.py); advanced training
and learning-rate controls are documented in [reproduction/README.md](reproduction/README.md).

### Three shared seeds

The default pipeline trains **each implementation three times**, with the same
ordered seed list. The default is `42, 43, 44`. To choose another list, set:

```json
{"seed": 7, "seeds": [7, 19, 31]}
```

These are fields within a complete protocol. Supply exactly three distinct
nonnegative 32-bit integers, with `seed` equal to the first. When `seeds` is
absent, Forge derives `seed`, `seed + 1`, and `seed + 2`.

Each repetition gets a separate workspace and its active seed in
`protocol["seed"]`. Checkpoints are selected on validation data and independently
replayed. The final MSE/MAE are arithmetic means of the three per-run metrics;
predictions are not averaged. All three repetitions must succeed. Deterministic
closed-form solvers may return identical results across seeds.

Historical archives retain their original single-seed results. This repetition
behavior applies to all three execution paths, including `--engine langgraph`.
The separate engine also performs two fresh streaming inference passes per seed.

### Useful flags

| Flag | Purpose |
|---|---|
| `--experiment NAME` | Group attempts under `<paper folder>/NAME/` |
| `--run-id NAME` | Name one attempt; an existing run directory is refused |
| `--output-root PATH` | Override the directory containing new run attempts |
| `--author-ref COMMIT_OR_TAG` | Pin the author repository revision; default is `HEAD` |
| `--model MODEL_NAME` | Select the Codex model for coding and optional judging |
| `--protocol FILE` | Supply reviewed controls instead of preset/PDF-only design |
| `--config FILE` | Supply a full experiment configuration instead of the input flags |
| `--build` | Force Docker image rebuilds in the default engine |
| `--no-export` | Keep full archives without creating a curated export |

Use `--config` to change controls such as `stage_timeout_seconds` (normally
7,200 seconds per coding session/training invocation). Paths for the PDF and CSV
in a config are resolved relative to that config file. Do not combine `--config`
with `--paper`, `--dataset`, `--author-repo`, or `--protocol`.

## Browse archived ETTh1 results

These selected exports are checked into the repository. Each row describes the
linked run under its own protocol. Check its result report and provenance for
the evaluated models, seeds, and controls before comparing runs.

| Paper | Method | Workflow | Numerical result | LLM alignment report |
|---|---|---|---|---|
| 1 | Linear / NLinear / DLinear | Separate LangGraph engine, result recheck | [Match](papers/point-forecasting/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/RESULTS.md) | [Report](papers/point-forecasting/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/benchmark/RESULTS.md) |
| 2 | FITS | Separate LangGraph engine | [Match](papers/point-forecasting/paper2/paper2.langgraph/committed/lg-20261201T184140Z-24a450/RESULTS.md) | [Report](papers/point-forecasting/paper2/paper2.langgraph/committed/lg-20261201T184140Z-24a450/benchmark/RESULTS.md) |
| 3 | OLS-Linear | Separate LangGraph engine | [Mismatch](papers/point-forecasting/paper3/paper3.langgraph/committed/lg-20261201T213454Z-9ff579/RESULTS.md) | [Report](papers/point-forecasting/paper3/paper3.langgraph/committed/lg-20261201T213454Z-9ff579/benchmark/RESULTS.md) |
| 4 | TimeBase | Earlier LangGraph orchestrator | [Match](papers/paper4/langgraph-14f5538/committed/paper4-three-seed-20261130/results/RESULTS.md) | — |
| 6 | CrossGNN | Default pipeline | [Mismatch](papers/point-forecasting/paper6/paper6.1/committed/20261019T173325Z-c2ccfa--20261019T174732Z-589fcb/results/RESULTS.md) | [Report](papers/point-forecasting/paper6/paper6.1/committed/20261019T173325Z-c2ccfa--20261019T174732Z-589fcb/benchmark/RESULTS.md) |
| 8 | PatchTST | Earlier LangGraph orchestrator | [Match](papers/paper8/langgraph-14f5538/committed/paper8-three-seed-20261130/results/RESULTS.md) | — |
| 12 | TimeMixer | Separate LangGraph engine | [Mismatch](papers/point-forecasting/paper12/paper12.langgraph/committed/lg-20261201T222225Z-b4da41/RESULTS.md) | [Report](papers/point-forecasting/paper12/paper12.langgraph/committed/lg-20261201T222225Z-b4da41/benchmark/RESULTS.md) |
| 13 | iTransformer | Separate LangGraph engine | [Match](papers/paper13/itransformer-etth1/committed/lg-20261202T155828Z-156b20/RESULTS.md) | Skipped |
| 14 | SimpleTM | Separate LangGraph engine | [Mismatch](papers/paper14/simpletm-etth1/committed/lg-20261202T175419Z-ec11aa/RESULTS.md) | Skipped |

The Paper 13 and 14 runs both completed across seeds 42, 43, and 44.
iTransformer's generated MSE and MAE were within 1% of the author reference.
SimpleTM's generated MSE was 21.38% higher and its MAE was 19.38% higher.
Both reports record differences between the paper and author code.

## Find and interpret results

For the default engine, `--experiment paper1.three-seeds` produces:

```text
papers/point-forecasting/paper1/paper1.three-seeds/
├── runs/<run-id>/
│   ├── inputs/                         # PDF, CSV, frozen protocol
│   ├── author/repo/                    # Pinned author checkout
│   ├── author/run/
│   │   ├── workspace/                  # Author source template
│   │   ├── seed-runs/seed-{42,43,44}/  # Per-seed inputs, training, replay, audit
│   │   └── results/metrics.json         # Per-seed metrics and averages
│   ├── paper-only/
│   │   ├── generated-code/             # Independent source template
│   │   ├── seed-runs/seed-{42,43,44}/  # Per-seed checkpoints and predictions
│   │   └── results/metrics.json         # Per-seed metrics and averages
│   ├── audit/                          # Host commands, events, errors
│   ├── manifest.json                   # Completion status and provenance
│   ├── benchmark.json                  # Numerical comparison and policy
│   ├── RESULTS.md                      # Numerical results to read first
│   └── audit-seal.json
├── evaluations/<run-id>/<evaluation-id>/
│   ├── RESULTS.md                      # LLM alignment scores and comments
│   ├── suite-results.json              # Structured scores and comments
│   ├── high.txt / low.txt / mixed.txt   # Detailed judge reasoning
│   ├── points.txt                      # Paper-derived evaluation criteria
│   └── audit/                          # Judge transcripts and commands
└── committed/<run-id>--<evaluation-id>/
    ├── results/RESULTS.md               # Exported numerical results
    ├── benchmark/RESULTS.md             # Exported alignment results
    ├── generated-code/                  # Curated independent source
    └── provenance.json
```

Without the optional judge, the default-engine export is named
`committed/<run-id>/`. The separate LangGraph engine puts its numerical report
directly at `committed/<run-id>/RESULTS.md`, with the frozen `contract.json`,
`provenance.json`, and author and generated metrics under `results/`. Its
exports with a judge report include `benchmark/RESULTS.md`.

Full run and evaluation archives are Git-ignored. Curated exports can be
committed and pushed through Git.

The numerical report uses standardized, held-out-test **MSE and MAE**, recomputed
by trusted Python code over all required stride-one windows. Lower is better.
The default 5% tolerance applies to each model/metric:

```text
relative gap = (generated mean − author mean) / abs(author mean)
```

A positive gap means the generated implementation has a larger error. The
outcome is `numerical_match`, `metric_mismatch`, or `execution_failure`. An author
value of zero only matches a generated value of zero. A completed execution may
still have a metric mismatch; completion and numerical agreement are separate.
Numerical agreement does not establish architectural fidelity. In the new
LangGraph engine, reference acceptance means faithful to the author repository
under shared controls; the independent branch is judged against the paper.
Paper/source differences are reported explicitly rather than forcing the author
model to change. See the engine guide for evidence and discrepancy records.

## Use the LLM alignment judge

Enable it during `run` with `--benchmark-suite autoreproduce`, or evaluate an
existing **complete, sealed** default-engine run without retraining:

```bash
python3 forge.py benchmark --run-dir PATH_TO_RUN
```

Add `--model MODEL_NAME` to select the judge. The integration uses pinned
[AutoReproduce](https://github.com/AI9Stars/AutoReproduce) evaluators on Forge's
custom task and protocol, rather than an official ReproduceBench leaderboard task.

| Evaluator | Evidence reviewed | Scoring |
|---|---|---|
| `high` | Generated source against paper/protocol-derived key requirements | Five criteria, each out of 20 |
| `low` | Generated source against the adapted author source | Structure, model details, training details, experimental integrity; each out of 25 |
| `mixed` | Generated source against both paper requirements and author source | Five criteria, each out of 20 |

Each review produces a score out of 100. New reports include a **Judge comment**
explaining the main strengths, deductions, and uncertainty, with a link to the
full component reasoning. Comments also appear in `suite-results.json`. Older
sealed reports may have scores with reasoning only in the companion `.txt` files.

The judge reads source text without execution tools. Python validates component
scores and sums them, rather than trusting the LLM's stated total. Judge scores
are separate qualitative assessments; they do not determine numerical pass/fail.
The three reviews can disagree because they use different evidence and rubrics.

For a complete, sealed run from the separate LangGraph engine, select that
engine when launching the judge:

```bash
.venv-langgraph/bin/python forge.py benchmark --engine langgraph \
  --run-dir PATH_TO_FULL_LANGGRAPH_RUN
```

Use the full `runs/<run-id>/` archive for standalone judging. The curated
`committed/<run-id>/` export is intended for browsing and seal verification.

The suite also reports an upstream numerical gap:
`abs(author − generated) / max(author, generated)`. This differs from the
signed author-denominator gap in Forge's numerical report.

## Monitor, verify, and export

The CLI prints the run folder and controller transcript paths as it starts each
stage. To keep a terminal log:

```bash
python3 -u forge.py run \
  --paper papers/point-forecasting/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --experiment paper1.three-seeds \
  --benchmark-suite autoreproduce > forge-run.log 2>&1
```

In another terminal, use `tail -f forge-run.log` and inspect the printed run path.
Coding transcripts are in `<stage>/audit/codex.jsonl`. Per-seed training logs,
checkpoints, and replay records live under `<stage>/seed-runs/seed-N/`. The
manifest is finalized at completion; consult live logs while a run is active.

Verify a completed run, evaluation, or curated export:

```bash
python3 forge.py verify --run-dir PATH_TO_ARCHIVE
```

Exports are automatic after successful runs and benchmarks. To export manually:

```bash
python3 forge.py export --run-dir PATH_TO_RUN
python3 forge.py export --run-dir PATH_TO_RUN --evaluation-dir PATH_TO_EVALUATION
```

The supplied evaluation must match that exact run and seal. Exports preserve
small source files, metrics, judge responses, protocol, and provenance. Large
checkpoints, predictions, inputs, raw transcripts, and the author checkout remain
in the full archive. Retraining or that original archive is required for replay.

Treat sealed artifacts as immutable. Editing one invalidates verification. Keep
the printed seal hash separately if you need to detect replacement of the entire
local seal. Historical paths inside relocated paper archives may describe their
original location; use the current catalog paths for new runs.

## Choose an engine

There are three execution paths. Their CLI selectors are distinct:

| Path | Selector | When to use it |
|---|---|---|
| Default Python/Docker pipeline | Omit `--engine`, or use `--engine legacy` | Standard three-seed runs and optional AutoReproduce judging described above |
| Earlier LangGraph orchestrator | `--engine legacy --orchestrator langgraph` | Existing Docker services plus planning/readiness reviews and bounded repair loops; compatible legacy output layout |
| Separate experimental LangGraph engine | `--engine langgraph` | New frozen contracts, branch verifiers, streaming test inference, persistence, and development improvement workflow |

### Earlier LangGraph orchestrator

Requires Python 3.10+ and the optional orchestration dependency:

```bash
python3.10 -m venv /tmp/forge-orchestration-env
/tmp/forge-orchestration-env/bin/python -m pip install -r reproduction/requirements-orchestration.txt
/tmp/forge-orchestration-env/bin/python forge.py run \
  --paper papers/point-forecasting/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --experiment paper1.orchestration \
  --orchestrator langgraph --planning-repairs 2 --execution-repairs 2 \
  --benchmark-suite autoreproduce
```

This path adds `GRAPH-RESULTS.md` and `graph-report.json`, including structured
review rationales and readiness/final-review consistency. Its final alignment
review is separate from the optional AutoReproduce suite. See the
[orchestration guide](reproduction/orchestration/README.md).

### Separate experimental engine

This experimental engine freezes a reproduction contract, evaluates the author
and paper-only implementations in separate branches, and performs fresh
streaming inference replay for each seed. The [archive index](#browse-archived-etth1-results)
shows results for several papers under their individual protocols. The engine
needs Python 3.10+ and its optional dependencies:

```bash
python3.10 -m venv .venv-langgraph
.venv-langgraph/bin/python -m pip install -r reproduction/langgraph_engine/requirements.txt
.venv-langgraph/bin/python forge.py preflight --engine langgraph
.venv-langgraph/bin/python forge.py plan --engine langgraph \
  --paper papers/point-forecasting/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --experiment paper1.experimental
```

When preflight reports `ready: true`, change `plan` to `run` to execute.
Use `--engine langgraph` for that engine's `verify`, `benchmark`, and `export`
commands too. Its interrupted-run recovery uses
`--resume PATH_TO_RUN` with identical input, model, mode, phase, budget, and
release flags. The default engine has no equivalent automatic resume command. A sealed new-engine
run stopped only by result review can use `recheck --engine langgraph --run-dir
PATH_TO_RUN`: this creates a separate review archive without retraining, changing
models, or reading protected observations. See the engine guide for eligibility.

For frozen releases, controlled/published modes, development/validation/held-out
phases, and the `improve` campaign command, follow the
[experimental engine guide](reproduction/langgraph_engine/README.md) and
[architecture reference](ARCHITECTURE.md).

## Troubleshooting

| Symptom | What to check |
|---|---|
| `preflight` reports `docker_daemon: false` | Start Docker and confirm the current user/process can access its socket; a permission restriction can look like an unavailable daemon |
| Login is missing or rejected | Check the file-backed Codex ChatGPT login and the `$CODEX_HOME` used by this process |
| First run spends a long time building | Read `audit/build-*.log`; verify registry/network access and Docker disk space |
| Protocol is rejected | Check CSV feature names, regular ordered timestamps, split coverage, supported optimizer/schedule, and exactly three distinct seeds |
| Training or replay fails | Read `audit/failure.log`, stage error logs, and the affected seed's `audit/training` or `audit/evaluation-service` logs |
| Judge fails after training completes | Numerical results can still be valid; inspect the separate evaluation report, then rerun `benchmark` against the completed sealed run |
| A run ID already exists | Use a new ID or let Forge generate one; failed attempts are retained |
| Verification fails | Compare against the original archive; files may have changed, disappeared, or been added after sealing |
| Wrong engine's export/benchmark command fails | Read the run manifest and use the matching engine selector |
| A paper needs weights, GPU, probabilistic output, or missing-value masks | Check its catalog entry and adapter support; point-forecasting support alone does not provide those capabilities |

Default-engine failures do not resume automatically. Fix the underlying issue and
start a new attempt. Keep the failed archive for diagnosis. See [FIXES.md](FIXES.md)
for recorded problems and recovery procedures.

## Development and further documentation

Run the host unit tests without launching a paper experiment:

```bash
python3 -m unittest discover -s reproduction/tests -v
```

LangGraph and NumPy tests require their optional dependencies; missing packages
cause those tests to be skipped. To include the earlier orchestration and trusted
evaluator tests, install `reproduction/requirements-orchestration.txt` and NumPy
in a temporary Python 3.10+ environment, then run the same discovery command.
Docker isolation integration tests are opt-in; see
[test_docker_isolation.py](reproduction/tests/test_docker_isolation.py).

| Reference | What it covers |
|---|---|
| [Paper catalog](papers/README.md) | Current folders, datasets, repositories, and runnable/planning-only entries |
| [Pipeline reference](reproduction/README.md) | Detailed controls, isolation, scoring, and export behavior |
| [Configuration validator](reproduction/configuration.py) | Accepted protocol fields and dataset checks |
| [Numerical policy](reproduction/benchmark-policy.json) | Metrics, reference, and tolerance |
| [Alignment integration](reproduction/suites.py) | Judge execution, score parsing, comments, and reports |
| [Earlier orchestration guide](reproduction/orchestration/README.md) | Bounded graph reviews using legacy Docker services |
| [Experimental engine guide](reproduction/langgraph_engine/README.md) | New engine setup, contracts, persistence, and improvement campaigns |
| [Architecture](ARCHITECTURE.md) | Experimental graph design and implementation scope |
| [Workflow diagram](diagrams/langgraph-workflow.drawio.png) | Visual overview of the LangGraph workflow |
| [Fix log](FIXES.md) | Traced failures and documented fixes |
