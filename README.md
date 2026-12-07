# Forge

Reproducing a machine learning paper takes more than getting an implementation to run. Papers can leave details such as preprocessing or training choices implicit, and those choices can affect the results. We built Forge to study whether an AI coding agent can independently implement a published method and recover comparable results, with enough evidence for a reviewer to understand any differences.

We built and evaluated the pipeline specifically for **time-series point forecasting**. The agent implements a forecasting method from the paper and dataset, while Forge runs the authors’ code separately as a reference. Both implementations use the same evaluation protocol. Forge records their forecast errors and can also run an LLM review to identify differences in how they implement the method.

## Pipeline

```mermaid
flowchart LR
    A[Paper and dataset] --> B[Freeze a shared protocol]
    B --> C[Author implementation]
    B --> D[Independent implementation]
    C --> E[Train and replay on shared seeds]
    D --> E
    E --> F[Compare MSE and MAE]
    F --> G[Optional LLM alignment review]
    G --> H[Export evidence]
```

**Docker** isolates the two implementations. **LangGraph** is available for orchestration and resumable runs. Both implementations use the same three seeds, typically **42, 43, and 44**, and Forge reports the mean error across them. [Architecture](ARCHITECTURE.md) · [LangGraph setup](reproduction/langgraph_engine/README.md)

## How to run

From the repository root, start Docker and make sure your Codex CLI login is available. Replace `paperN` with the numbered folder in the [paper index](papers/README.md) and set the author repository URL. Change the dataset path if the paper uses a different CSV.

```bash
PAPER=paperN
AUTHOR_REPO=https://github.com/OWNER/REPO

python3 forge.py preflight
python3 -u forge.py run \
  --paper "papers/${PAPER}/${PAPER}.pdf" \
  --dataset datasets/ETTh1.csv \
  --author-repo "$AUTHOR_REPO" \
  --experiment "${PAPER}.1" \
  --benchmark-suite autoreproduce
```

The benchmark flag adds the LLM judge. To use LangGraph, install its dependencies and add `--engine langgraph`. [Run options](reproduction/README.md) · [LangGraph commands](reproduction/langgraph_engine/README.md#same-inputs-switch-the-engine)

## Where to find evidence

Open `papers/paperN/<experiment>/committed/<export-id>/`. This [completed example][example-export] shows the export layout.

| Evidence | Where to look |
|---|---|
| Numerical results | [`results/RESULTS.md`][example-results] for MSE, MAE, and gaps. LangGraph exports place `RESULTS.md` at the export root. |
| LLM judge report | [`benchmark/RESULTS.md`][example-judge] for alignment scores, feedback, and detailed assessments. |
| Generated implementation | [`generated-code/`][example-code] |
| Runtime logs | `runs/<run-id>/audit/events.jsonl` in the full run archive. LangGraph also records final state in `graph-result.json`. |
| Protocol and provenance | [`protocol.json`][example-protocol] or `contract.json`, and [`provenance.json`][example-provenance] for inputs, author revision, and audit details. |

[example-export]: papers/paper26/paper26.1/committed/20261207T162702Z-d93124--20261207T212944Z-6e4d6d/
[example-results]: papers/paper26/paper26.1/committed/20261207T162702Z-d93124--20261207T212944Z-6e4d6d/results/RESULTS.md
[example-judge]: papers/paper26/paper26.1/committed/20261207T162702Z-d93124--20261207T212944Z-6e4d6d/benchmark/RESULTS.md
[example-code]: papers/paper26/paper26.1/committed/20261207T162702Z-d93124--20261207T212944Z-6e4d6d/generated-code/
[example-protocol]: papers/paper26/paper26.1/committed/20261207T162702Z-d93124--20261207T212944Z-6e4d6d/protocol.json
[example-provenance]: papers/paper26/paper26.1/committed/20261207T162702Z-d93124--20261207T212944Z-6e4d6d/provenance.json
