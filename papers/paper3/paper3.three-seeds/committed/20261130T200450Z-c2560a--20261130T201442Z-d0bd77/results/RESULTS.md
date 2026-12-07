# paper3.three-seeds reproduction benchmark

Outcome: numerical_match. Execution rate: 100%.

Reference: fresh author inference replay; published numbers are context only.

Metrics: arithmetic mean of three independently trained runs; seeds 42, 43, 44. Per-seed metrics are retained in each stage metrics.json.

| Model | Metric | Author | Generated | Relative gap | Within tolerance |
|---|---|---:|---:|---:|---|
| OLS | mse | 0.432023 | 0.434102 | +0.48% | True |
| OLS | mae | 0.444875 | 0.449698 | +1.08% | True |
| OLS_IN | mse | 0.435720 | 0.445608 | +2.27% | True |
| OLS_IN | mae | 0.447121 | 0.461808 | +3.28% | True |

## Execution and provenance

- author: evaluated; 289.2 seconds. 
- paper-only: evaluated; 226.9 seconds. 

Inspect stage implementation reports, replay execution records, and audit traces for method fidelity or copied-result concerns. Numerical agreement is not proof of architectural correctness.
