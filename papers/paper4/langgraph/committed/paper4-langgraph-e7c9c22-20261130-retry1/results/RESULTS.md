# langgraph reproduction benchmark

Outcome: numerical_match. Execution rate: 100%.

Reference: fresh author inference replay; published numbers are context only.

| Model | Metric | Author | Generated | Relative gap | Within tolerance |
|---|---|---:|---:|---:|---|
| TimeBase | mse | 0.439132 | 0.439132 | -0.00% | True |
| TimeBase | mae | 0.439838 | 0.439838 | -0.00% | True |

## Execution and provenance

- author: evaluated; 0.0 seconds. 
- paper-only: evaluated; 0.0 seconds. 

Inspect stage implementation reports, replay execution records, and audit traces for method fidelity or copied-result concerns. Numerical agreement is not proof of architectural correctness.
