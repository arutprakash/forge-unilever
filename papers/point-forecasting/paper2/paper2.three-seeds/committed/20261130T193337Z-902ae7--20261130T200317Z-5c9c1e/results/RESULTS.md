# paper2.three-seeds reproduction benchmark

Outcome: numerical_match. Execution rate: 100%.

Reference: fresh author inference replay; published numbers are context only.

Metrics: arithmetic mean of three independently trained runs; seeds 42, 43, 44. Per-seed metrics are retained in each stage metrics.json.

| Model | Metric | Author | Generated | Relative gap | Within tolerance |
|---|---|---:|---:|---:|---|
| FITS | mse | 0.432993 | 0.434075 | +0.25% | True |
| FITS | mae | 0.446090 | 0.447286 | +0.27% | True |

## Execution and provenance

- author: evaluated; 866.9 seconds. 
- paper-only: evaluated; 846.2 seconds. 

Inspect stage implementation reports, replay execution records, and audit traces for method fidelity or copied-result concerns. Numerical agreement is not proof of architectural correctness.
