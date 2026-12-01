# LangGraph reproduction

Status: complete
Mode: controlled; phase: development
Model: None; release: langgraph-base-v1

## Independent outcomes

- Execution / protocol verification: verified
- Numerical comparison: numerical_match
- Alignment stage: complete
- Reference acceptance means author-code fidelity; paper-only fidelity is assessed separately.
- Method and training verifiers supply evidence, not correctness proofs.
- Epoch records are declarations checked against logs, not trusted optimizer instrumentation.
- Post-test feedback is never routed to implementation agents.

## Author reference versus paper

The reference preserves author code; these differences do not assert paper fidelity.

- Zero-frequency component before inverse FFT: The paper describes adding a zero DC component after interpolation; the author model includes the input DC bin in the learned projection and writes its outputs starting at index zero, without inserting a zero DC component.

Metrics are arithmetic means over shared seeds: 42, 43, 44.

| Model | Metric | Author | Generated | Relative gap |
|---|---|---:|---:|---:|
| FITS | mse | 0.433109 | 0.438328 | 1.21% |
| FITS | mae | 0.445323 | 0.452223 | 1.55% |
