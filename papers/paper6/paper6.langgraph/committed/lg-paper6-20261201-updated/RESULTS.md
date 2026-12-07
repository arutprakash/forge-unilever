# LangGraph reproduction

Status: complete
Mode: controlled; phase: development
Model: None; release: langgraph-base-v1

## Independent outcomes

- Execution / protocol verification: verified
- Numerical comparison: metric_mismatch
- Alignment stage: complete
- Reference acceptance means author-code fidelity; paper-only fidelity is assessed separately.
- Method and training verifiers supply evidence, not correctness proofs.
- Epoch records are declarations checked against logs, not trusted optimizer instrumentation.
- Post-test feedback is never routed to implementation agents.

## Author reference versus paper

The reference preserves author code; these differences do not assert paper fidelity.

- Multi-scale selection and length: The paper selects S frequency amplitudes per multivariate series and concatenates their pooled lengths. The author averages amplitudes across the batch as well as variables, prepends period 1 to four selected frequencies, and pads or truncates the concatenation to twice the lookback.
- Temporal graph restriction and normalization: The paper specifies ceil(K/period) neighbors per scale, same-scale trend neighbors, and per-node renormalization. The author uses floor division with a minimum of five, indexes adjacent positions without a scale boundary check, and applies masked softmax on dimension 0.
- Graph messages and negative weights: The paper specifies normalized graph feature updates and normalized negative reciprocal correlation weights. The author uses second-order graph convolution with GELU, dropout and residuals without the stated L2 normalization, and applies softmax to 1/(adj+1) for negative weights.
- Decoder input length: The paper describes mapping the concatenated multi-scale temporal length to the forecast length. The author takes the first lookback-length nodes after its feature projection and maps that length to the forecast; it also subtracts and restores the final input observation with its default anti-OOD setting.

Metrics are arithmetic means over shared seeds: 42, 43, 44.

| Model | Metric | Author | Generated | Relative gap |
|---|---|---:|---:|---:|
| CrossGNN | mse | 0.448501 | 0.849136 | 89.33% |
| CrossGNN | mae | 0.450539 | 0.647313 | 43.68% |
