# paper3.langgraph reproduction benchmark

Outcome: numerical_match. Execution rate: 100%.

Reference: fresh author inference replay; published numbers are context only.

| Model | Metric | Author | Generated | Relative gap | Within tolerance |
|---|---|---:|---:|---:|---|
| OLS | mse | 0.373436 | 0.373436 | -0.00% | True |
| OLS | mae | 0.399282 | 0.399282 | -0.00% | True |
| OLS_IN | mse | 0.373588 | 0.373532 | -0.02% | True |
| OLS_IN | mae | 0.399523 | 0.399585 | +0.02% | True |

## Execution and provenance

- author: evaluated; 0.0 seconds. 
- paper-only: evaluated; 0.0 seconds. 

Inspect stage implementation reports, replay execution records, and audit traces for method fidelity or copied-result concerns. Numerical agreement is not proof of architectural correctness.
