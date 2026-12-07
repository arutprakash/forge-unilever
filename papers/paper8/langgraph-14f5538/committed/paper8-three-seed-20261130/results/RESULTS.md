# langgraph-14f5538 reproduction benchmark

Outcome: numerical_match. Execution rate: 100%.

Reference: fresh author inference replay; published numbers are context only.

Metrics: arithmetic mean of three independently trained runs; seeds 42, 43, 44. Per-seed metrics are retained in each stage metrics.json.

| Model | Metric | Author | Generated | Relative gap | Within tolerance |
|---|---|---:|---:|---:|---|
| PatchTST | mse | 0.426601 | 0.431339 | +1.11% | True |
| PatchTST | mae | 0.448875 | 0.451628 | +0.61% | True |

## Execution and provenance

- author: evaluated; 0.0 seconds. 
- paper-only: evaluated; 0.0 seconds. 

Inspect stage implementation reports, replay execution records, and audit traces for method fidelity or copied-result concerns. Numerical agreement is not proof of architectural correctness.
