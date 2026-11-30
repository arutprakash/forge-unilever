# LangGraph result recheck

Status: complete
Numerical comparison: numerical_match
Shared seeds: 42, 43, 44
Original sealed run: /Users/adelaiderow/forge-unilever/papers/point-forecasting/paper1/paper1.langgraph/runs/lg-20261130T203336Z-43c937

Post-test result review only; no training, inference, data or model changes.

See comparison.json, results/, agents/result-verifier/, and alignment/ for evidence.

| Model | Metric | Author mean | Generated mean | Relative gap |
|---|---|---:|---:|---:|
| Linear | mse | 0.383487 | 0.383487 | +0.00% |
| Linear | mae | 0.406375 | 0.406375 | +0.00% |
| NLinear | mse | 0.390277 | 0.390277 | +0.00% |
| NLinear | mae | 0.407930 | 0.407930 | +0.00% |
| DLinear | mse | 0.380956 | 0.380956 | -0.00% |
| DLinear | mae | 0.404871 | 0.404871 | -0.00% |

[Alignment scores and comments](alignment/RESULTS.md)
