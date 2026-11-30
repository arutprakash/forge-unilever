# AutoReproduce custom-task evaluation

Status: complete.

custom-task evaluation; not an official ReproduceBench leaderboard result

| Alignment evaluator | Score / 100 | Judge comment |
|---|---:|---|
| high | 90 | The three model implementations match their specified forecasting operations, and the windowing and standardization largely follow the protocol. Deductions reflect the missing hourly timestamp check, the absence of runs for all required seeds, and the lack of reported test MSE and MAE. [Details](high.txt) |
| low | 87 | The replica preserves the main forecasting paths, decomposition and training procedure, but missing linear biases change every model. Individual-channel support, protocol validation and smoke-run behavior also differ. [Details](low.txt) |
| mixed | 80 | The three forecasting architectures preserve the paper’s core mechanisms, and preprocessing and checkpoint selection closely follow the protocol. The generated models omit the reference biases, while the supplied training workflow runs one seed per invocation and does not calculate the required test metrics. [Details](mixed.txt) |

Execution rate: 100%.

| Model | Metric | Upstream performance gap |
|---|---|---:|
| Linear | mse | 0.04% |
| Linear | mae | 0.14% |
| NLinear | mse | 0.04% |
| NLinear | mae | 0.03% |
| DLinear | mse | 0.03% |
| DLinear | mae | 0.19% |

## Adaptations

- Existing Codex ChatGPT login replaces upstream query_model API transport; upstream o1/temp=0.6 is not reproduced.
- Recursive Python source is bundled into one top-level file for upstream glob readers; no candidate/reference code executes.
- FITS and the frozen Forge protocol replace curated ReproduceBench tasks/reference code.
- Key points are generated retrospectively from PDF and frozen protocol, not preregistered for this existing run.
- Source and paper text are untrusted judge inputs; alignment scores are model judgments, not proof of correctness.
