# paper26.1 reproduction benchmark

Outcome: numerical_match. Execution rate: 100%.

Reference: fresh author inference replay; published numbers are context only.

Metrics: arithmetic mean of three independently trained runs; seeds 42, 43, 44. Per-seed metrics are retained in each stage metrics.json.

| Model | Metric | Author | Generated | Relative gap | Within tolerance |
|---|---|---:|---:|---:|---|
| TimeEmb | mse | 0.428228 | 0.433785 | +1.30% | True |
| TimeEmb | mae | 0.445030 | 0.445113 | +0.02% | True |

## Execution and provenance

- author: evaluated; 8657.1 seconds. 
- paper-only: evaluated; 6822.0 seconds. 

Inspect stage implementation reports, replay execution records, and audit traces for method fidelity or copied-result concerns. Numerical agreement is not proof of architectural correctness.
