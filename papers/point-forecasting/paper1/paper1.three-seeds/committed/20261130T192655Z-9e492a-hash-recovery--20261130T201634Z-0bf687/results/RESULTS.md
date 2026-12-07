# paper1.three-seeds reproduction benchmark

Outcome: numerical_match. Execution rate: 100%.

Reference: fresh author inference replay; published numbers are context only.

Metrics: arithmetic mean of three independently trained runs; seeds 42, 43, 44. Per-seed metrics are retained in each stage metrics.json.

| Model | Metric | Author | Generated | Relative gap | Within tolerance |
|---|---|---:|---:|---:|---|
| Linear | mse | 0.379446 | 0.379278 | -0.04% | True |
| Linear | mae | 0.402655 | 0.403215 | +0.14% | True |
| NLinear | mse | 0.385156 | 0.384998 | -0.04% | True |
| NLinear | mae | 0.404214 | 0.404094 | -0.03% | True |
| DLinear | mse | 0.383763 | 0.383877 | +0.03% | True |
| DLinear | mae | 0.407000 | 0.407773 | +0.19% | True |

## Execution and provenance

- author: evaluated; 0.0 seconds. 
- paper-only: evaluated; 0.0 seconds. 

Inspect stage implementation reports, replay execution records, and audit traces for method fidelity or copied-result concerns. Numerical agreement is not proof of architectural correctness.
