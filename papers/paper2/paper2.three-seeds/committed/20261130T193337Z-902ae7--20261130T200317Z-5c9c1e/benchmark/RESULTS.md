# AutoReproduce custom-task evaluation

Status: complete.

custom-task evaluation; not an official ReproduceBench leaderboard result

| Alignment evaluator | Score / 100 | Judge comment |
|---|---:|---|
| high | 89 | The FITS frequency-domain model, reconstruction, validation selection, and data preparation closely follow the criteria. The main deductions are for running only one prescribed seed and omitting test metric reporting and the across-seed aggregate; runtime results and dataset contents were not provided. [Details](high.txt) |
| low | 77 | Both implementations preserve the main FITS workflow and much of the training procedure, but frequency handling, normalization, reconstruction, and the cutoff search differ in ways that can change results. [Details](low.txt) |
| mixed | 74 | The implementation captures FITS’ reversible normalization, shared complex interpolation, reconstruction, and validation-based selection. Deductions reflect shifted frequency bins and a forced zero DC component, plus missing execution and reporting for all prescribed seeds and missing test MSE and MAE reporting. [Details](mixed.txt) |

Execution rate: 100%.

| Model | Metric | Upstream performance gap |
|---|---|---:|
| FITS | mse | 0.25% |
| FITS | mae | 0.27% |

## Adaptations

- Existing Codex ChatGPT login replaces upstream query_model API transport; upstream o1/temp=0.6 is not reproduced.
- Recursive Python source is bundled into one top-level file for upstream glob readers; no candidate/reference code executes.
- FITS and the frozen Forge protocol replace curated ReproduceBench tasks/reference code.
- Key points are generated retrospectively from PDF and frozen protocol, not preregistered for this existing run.
- Source and paper text are untrusted judge inputs; alignment scores are model judgments, not proof of correctness.
