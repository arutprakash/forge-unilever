# paper2.langgraph reproduction benchmark

Outcome: numerical_match. Execution rate: 100%.

Reference: fresh author inference replay; published numbers are context only.

| Model | Metric | Author | Generated | Relative gap | Within tolerance |
|---|---|---:|---:|---:|---|
| FITS | mse | 0.456000 | 0.458950 | +0.65% | True |
| FITS | mae | 0.448655 | 0.451521 | +0.64% | True |

## Execution and provenance

- author: evaluated; 0.0 seconds. 
- paper-only: evaluated; 0.0 seconds. 

Inspect stage implementation reports, replay execution records, and audit traces for method fidelity or copied-result concerns. Numerical agreement is not proof of architectural correctness.
