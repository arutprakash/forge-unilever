# Alignment evaluation

upstream evaluators on custom tasks, not official ReproduceBench leaderboard

| Alignment evaluator | Score / 100 | Judge comment |
|---|---:|---|
| high | 99 | The implementation matches the specified model and controlled training choices; the deduction reflects uncertainty about replay determinism and finite outputs without execution evidence. [Details](high.txt) |
| low | 97 | Shared temporal models and controlled training closely match; deductions reflect the optional author configuration, input-gradient behavior, and differing failure handling, with execution outcomes unverified. [Details](low.txt) |
| mixed | 99 | The core models, preprocessing, and controlled training match the reference closely; the deduction reflects the missing explicit output-shape check, and replay remains unverified by execution. [Details](mixed.txt) |
