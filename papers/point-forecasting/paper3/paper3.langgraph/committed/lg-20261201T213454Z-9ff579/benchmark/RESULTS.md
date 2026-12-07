# Alignment evaluation

upstream evaluators on custom tasks, not official ReproduceBench leaderboard

| Alignment evaluator | Score / 100 | Judge comment |
|---|---:|---|
| high | 86 | The paper-only implementation closely matches the affine, channel-independent OLS and preprocessing requirements; deductions reflect the unavailable author-reference review and missing execution and host-evaluation evidence. [Details](high.txt) |
| low | 78 | Both branches share affine forecasting, preprocessing, and window coverage; deductions reflect different parameter sharing and fitting objectives, while final test behavior and measured performance remain unobserved. [Details](low.txt) |
| mixed | 95 | The implementations satisfy their respective model roles and the stated preprocessing and forecast requirements; solver execution and host-level seed and test evaluation remain unverified from the supplied evidence. [Details](mixed.txt) |
