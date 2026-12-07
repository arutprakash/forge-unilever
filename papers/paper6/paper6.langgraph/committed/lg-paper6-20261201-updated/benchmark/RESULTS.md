# Alignment evaluation

upstream evaluators on custom tasks, not official ReproduceBench leaderboard

| Alignment evaluator | Score / 100 | Judge comment |
|---|---:|---|
| high | 87 | The paper-only model and training procedure closely follow the frozen choices; deductions reflect the missing author-reference evidence and uncertainty about the complete execution interface. [Details](high.txt) |
| low | 67 | Shared forecasting stages and controlled training support comparability, while substantial graph and decoder differences prevent equivalence; host-managed evaluation remains unverified. [Details](low.txt) |
| mixed | 96 | The paper-only implementation closely follows the frozen model and training choices, while the supplied author model retains its distinct computations; deductions reflect the absence of a visible discrepancy record, and execution remains unverified. [Details](mixed.txt) |
