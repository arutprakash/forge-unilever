# Alignment evaluation

upstream evaluators on custom tasks, not official ReproduceBench leaderboard

| Alignment evaluator | Score / 100 | Judge comment |
|---|---:|---|
| high | 98 | The implementation closely follows the specified architecture, data windows and training controls; the deduction reflects the missing hourly timestamp check, while host-side evaluation and completed runs remain unverified. [Details](high.txt) |
| low | 80 | Shared multiscale mixing and controlled training are strengths; input representation, normalization, output heads, initialization, and timestamp checking account for the deductions, while actual run behavior remains unverified. [Details](low.txt) |
| mixed | 94 | The paper-only architecture and controlled training logic closely follow the frozen contract; deductions reflect missing timestamp validation, loading test rows before slicing, and unavailable execution and evaluation evidence. [Details](mixed.txt) |
