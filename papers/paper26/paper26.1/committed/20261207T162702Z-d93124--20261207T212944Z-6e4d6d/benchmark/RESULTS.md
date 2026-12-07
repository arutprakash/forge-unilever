# AutoReproduce custom-task evaluation

Status: complete.

custom-task evaluation; not an official ReproduceBench leaderboard result

| Alignment evaluator | Score / 100 | Judge comment |
|---|---:|---|
| high | 82 | The core spectral model, temporal projection, normalization, and combined loss closely follow the specified method. The bank-size search can select an incompatible model, and the training and evaluation workflow omits the required three-seed runs and test metric reporting. No execution results are available to establish the selected configuration or measured performance. [Details](high.txt) |
| low | 67 | The replication preserves the broad forecasting pipeline, MLP, optimizer, search grid, and evaluation structure. Material differences in spectral filtering, normalization, time indexing, loss, and random initialization limit model and experimental equivalence. [Details](low.txt) |
| mixed | 63 | The implementation captures the main spectral fusion and temporal projection, uses the correct last-input timestamp, and implements much of the data and checkpoint workflow. Fidelity is reduced by selectable non-hourly bank sizes, differences in spectral parameterization and loss, and the absence of three-seed test metrics and aggregate reporting. [Details](mixed.txt) |

Execution rate: 100%.

| Model | Metric | Upstream performance gap |
|---|---|---:|
| TimeEmb | mse | 1.28% |
| TimeEmb | mae | 0.02% |

## Adaptations

- Existing Codex ChatGPT login replaces upstream query_model API transport; upstream o1/temp=0.6 is not reproduced.
- Recursive Python source is bundled into one top-level file for upstream glob readers; no candidate/reference code executes.
- FITS and the frozen Forge protocol replace curated ReproduceBench tasks/reference code.
- Key points are generated retrospectively from PDF and frozen protocol, not preregistered for this existing run.
- Source and paper text are untrusted judge inputs; alignment scores are model judgments, not proof of correctness.
