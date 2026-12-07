# AutoReproduce custom-task evaluation

Status: complete.

custom-task evaluation; not an official ReproduceBench leaderboard result

| Alignment evaluator | Score / 100 | Judge comment |
|---|---:|---|
| high | 93 | The two channelwise models and their stable, unregularized least-squares fits closely match the requested formulations. Deductions reflect the missing multi-seed runs and test metrics, unverified hourly timestamps, and the ordering of test forecasting relative to selection of both models. [Details](high.txt) |
| low | 66 | Both implementations use direct linear forecasts, training-only scaling, matching window boundaries, and closed-form fitting. Separate channel models, unregularized fitting, a different normalization formula, and earlier test access prevent equivalence. [Details](low.txt) |
| mixed | 68 | The core forecasting and stable closed-form fitting are present, with correct training-only standardization and window construction. Deductions reflect channel-specific rather than pooled fitting, different normalization stability, missing reported test metrics and three-seed orchestration, and test forecasts being generated before both models are selected. [Details](mixed.txt) |

Execution rate: 100%.

| Model | Metric | Upstream performance gap |
|---|---|---:|
| OLS | mse | 0.48% |
| OLS | mae | 1.07% |
| OLS_IN | mse | 2.22% |
| OLS_IN | mae | 3.18% |

## Adaptations

- Existing Codex ChatGPT login replaces upstream query_model API transport; upstream o1/temp=0.6 is not reproduced.
- Recursive Python source is bundled into one top-level file for upstream glob readers; no candidate/reference code executes.
- FITS and the frozen Forge protocol replace curated ReproduceBench tasks/reference code.
- Key points are generated retrospectively from PDF and frozen protocol, not preregistered for this existing run.
- Source and paper text are untrusted judge inputs; alignment scores are model judgments, not proof of correctness.
