# Forge

## Project description

Forge is a paper-to-code reproduction pipeline built specifically for **regular numeric time-series point forecasting**. It takes a research paper PDF, a forecasting CSV, and the author's repository. It compares an independent implementation generated from the paper with a separately executed author implementation under the same experiment protocol.

## Pipeline and architecture

```mermaid
flowchart TD
    A[Paper PDF and dataset] --> P[Plan and freeze the shared protocol]
    P --> R[Adapt the pinned author code in isolation]
    P --> G[Generate an independent implementation from the paper]
    R --> T[Train both implementations on the same three seeds]
    G --> T
    T --> V[Replay selected checkpoints and compute MSE and MAE]
    V --> J{Alignment suite enabled?}
    J -->|Yes| K[Score paper, code, and mixed alignment]
    K --> S[Seal and export evidence]
    J -->|No| S
```

The protocol fixes the target models, chronological splits, preprocessing, training controls, and evaluation. Docker isolates the author and paper-only workspaces. The independent implementation uses the paper, approved data, and frozen protocol. Author code, author results, and held-out evaluation feedback stay outside its workspace. Each branch selects checkpoints on validation data. Trusted evaluation replays the checkpoints and averages the test metrics across the shared seeds, typically **42, 43, and 44**.

The optional LLM judge runs after implementation. It scores paper fidelity, similarity to author code, and paper fidelity with both implementations in view. Each score comes with an explanation that helps reviewers identify possible sources of a numerical gap. Numerical agreement measures forecast error and the judge assesses implementation choices.

[Architecture notes](ARCHITECTURE.md) · [LangGraph workflow and persistence](reproduction/langgraph_engine/README.md) · [Pipeline reference](reproduction/README.md)

## How to run

Run these commands from the repository root. The LangGraph example requires Python 3.10+, a running Docker daemon, and an existing file-backed Codex ChatGPT login. The first run can build Docker images. The CLI defaults to the legacy engine when `--engine` is omitted.

```bash
python3 -m venv .venv-langgraph
.venv-langgraph/bin/python -m pip install -r reproduction/langgraph_engine/requirements.txt
.venv-langgraph/bin/python forge.py preflight --engine langgraph
```

### Paper 1 example

Paper 1 covers Linear, NLinear, and DLinear. Start with the [paper PDF](papers/paper1/paper1.pdf) and [ETTh1 dataset](datasets/ETTh1.csv). This plan command inspects the configuration without starting agents, building images, or training.

```bash
.venv-langgraph/bin/python forge.py plan --engine langgraph \
  --paper papers/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --author-ref 0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6 \
  --experiment paper1.langgraph
```

Run the experiment and alignment suite with the same inputs. The author revision below is the one recorded in the Paper 1 export.

```bash
.venv-langgraph/bin/python -u forge.py run --engine langgraph \
  --paper papers/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --author-ref 0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6 \
  --experiment paper1.langgraph \
  --phase development \
  --benchmark-suite autoreproduce
```

Add `--model MODEL_NAME` to pin a model available to your login. Omit `--benchmark-suite autoreproduce` to run only the numerical comparison. For reviewed experiment controls, pass a complete protocol with `--protocol PATH`. See the [paper catalog](papers/README.md) for other inputs and the [engine guide](reproduction/langgraph_engine/README.md) for resume and configuration options.

## Review a run

### Paper 1 artifacts

These links point to the same [committed Paper 1 LangGraph export][paper1-export]. The export includes a result recheck of an earlier sealed execution.

| What to review | Where to look |
|---|---|
| Numerical results | [Results summary][paper1-results] and [machine-readable comparison][paper1-comparison]. Check the run outcome and per-model MSE and MAE gaps. Positive gaps mean higher generated error. |
| Per-seed results | [Author metrics][paper1-author] and [generated metrics][paper1-generated]. Both retain seed-level results and replay evidence. |
| LLM judge feedback | [Alignment report][paper1-judge], [structured scores][paper1-scores], and the detailed [paper][paper1-high], [code][paper1-low], and [mixed][paper1-mixed] assessments. |
| Experiment rules | [Frozen contract][paper1-contract] and [contract lock][paper1-lock]. Check the target models, data split, preprocessing, evaluation, and rubric. |
| Verified evidence and generated source | [Verified records][paper1-verified] and [generated code][paper1-code]. Review the recorded checks alongside the implementation. |
| Provenance and integrity | [Provenance][paper1-provenance] and [audit seal][paper1-seal]. Check the original run ID, author commit, engine fingerprint, and input hashes. |

### LangGraph logs and checkpoints

The CLI prints the full run directory, typically `papers/paper1/paper1.langgraph/runs/<run-id>/`. In that archive, inspect:

| Evidence | Path relative to the full run |
|---|---|
| Stage and command events | `audit/events.jsonl` |
| Final graph state and run status | `graph-result.json` and `manifest.json` |
| Agent and judge transcripts | `agents/<stage>/transcript.jsonl` and `text-agents/<stage>/transcript.jsonl` |
| Training logs and checkpoint evidence | `branches/<branch>/training-<attempt>/seed-<seed>/` |
| Numerical metrics and alignment | `results/`, `comparison.json`, and `alignment/RESULTS.md` when enabled |

Resumable SQLite state lives in the experiment's `graph-state/` directory. To follow a fresh run, use `tail -f PATH_TO_RUN/audit/events.jsonl`. For the Paper 1 export above, [provenance][paper1-provenance] identifies the original archive as `lg-20261130T203336Z-43c937`. The full archive, including raw logs and checkpoints, needs to be obtained from the machine or storage that retained it. The checkout contains the curated export.

### Verify the evidence

Verify the full archive or the curated export before relying on it. For example:

```bash
.venv-langgraph/bin/python forge.py verify --engine langgraph --run-dir \
  papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac
```

Check the manifest for completion, the comparison for the numerical outcome, and the judge report for its separate alignment outcome. [Fix history](FIXES.md) documents known failures and recovery steps.

### Further reference

- [Experiment controls, legacy commands, and exports](reproduction/README.md)
- [LangGraph setup, resume, and recovery](reproduction/langgraph_engine/README.md)
- [Numerical comparison policy](reproduction/benchmark-policy.json)
- [Judge score validation](reproduction/suites.py)

Run host tests with `python3 -m unittest discover -s reproduction/tests -v`. Install the optional engine dependencies to include LangGraph tests.

[paper1-export]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/
[paper1-results]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/RESULTS.md
[paper1-comparison]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/comparison.json
[paper1-author]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/results/author/metrics.json
[paper1-generated]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/results/generated/metrics.json
[paper1-judge]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/benchmark/RESULTS.md
[paper1-scores]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/benchmark/suite-results.json
[paper1-high]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/benchmark/high.txt
[paper1-low]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/benchmark/low.txt
[paper1-mixed]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/benchmark/mixed.txt
[paper1-contract]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/contract.json
[paper1-lock]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/contract-lock.json
[paper1-verified]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/verified-records.json
[paper1-code]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/generated-code/
[paper1-provenance]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/provenance.json
[paper1-seal]: papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/audit-seal.json
