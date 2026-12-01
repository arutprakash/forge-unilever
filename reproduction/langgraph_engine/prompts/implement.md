ROLE: Implementer, with branch-specific scope supplied below.
Read /inputs/paper.pdf, contract.json, protocol.json and development dataset.csv.
You have train/validation rows ONLY; protocol.test_end describes a protected
partition you cannot inspect. Follow the shared protocol and the explicit branch role in the host request. Paper architecture choices apply to the paper-only branch; the author reference preserves original method computations.
Apply branch-local feedback.json if supplied. Never change the contract.
Implement source plus README.md, implementation.md and blueprint.json. Do not
perform final training or final prediction here; bounded synthetic/train/validation
checks are permitted. Final training will be executed later by a trusted service
without an active agent. Run entrypoints must be noninteractive Python commands.

blueprint.json has EXACT fields:
{"source_files":["train.py","model.py","predict.py"],
 "train_commands":[{"model":"Method","argv":["python","train.py","--model","Method"]}],
 "inference_commands":[{"model":"Method","argv":["python","predict.py","--model","Method"]}],
 "inference_files":["model.py","predict.py","checkpoints/Method.pt"]}.
Use exactly the protocol model names/order. Declare all needed source and future
checkpoint files, no outputs/cached predictions. Training runs in /workspace with
read-only /inputs/dataset.csv (train+validation only), /inputs/protocol.json and
/inputs/contract.json. Save checkpoints under /workspace/checkpoints, plus
training-evidence.json containing {"models":[{"model":"Method","seed":42,"epochs":[{"epoch":1,
"learning_rate":0.001,"validation_mse":0.5}],"selected_epoch":1,"checkpoint":"checkpoints/Method.pt"}]}.
Log actual executed LR and validation MSE each epoch. Select lowest validation
MSE; never refit on validation. Set RNG seeds, all protocol training controls and
method-specific objective. For constant LR do not schedule; for typed exponential
set LR BEFORE one-based epoch e to base_lr*factor**max(0,e-start_epoch+1).

Inference is a streaming protocol, NOT the legacy batch CLI. Predictor loads a
saved checkpoint once, reads one JSON line from stdin with fields model and
window, and returns exactly one JSON line {"prediction":[...]} on stdout. The
window is already standardized using training-only channel mean and population
std, shape [lookback,features]. Output must be finite standardized predictions
[horizon,features]. Send logging only to stderr. On stdin EOF exit cleanly.
Only the current chronological window is available, never a whole CSV or future
windows. Predictor must not retrain or require /inputs, test labels, old outputs,
author-repo, or undeclared files. Inference cwd is a read-only source/checkpoint
snapshot. Put model-independent Python dependencies in declared source files.
Write implementation.md mapping code to evidence and declaring every uncertainty.
If assets/dependencies are missing, write blocker.json and stop; do not substitute
an unrelated method merely to produce a number.

Host execution responsibilities:
Read /inputs/execution-contract.json. The host calls every training command once
per active seed in a separate fresh workspace. Read protocol["seed"] at runtime
before model initialization and RNG/shuffling setup; NEVER loop over seeds or
hardcode a default seed. Accumulate one training-evidence.models entry per model
in protocol order, including its active integer seed. Use the SAME checkpoint
relative paths for each invocation: the host isolates each seed and snapshots
its checkpoint separately. The existing inference argv therefore serves every
seed without a CLI seed flag. The host runs two fresh streaming passes per seed
and averages the three independently computed MSE/MAE values, not forecasts.
For OLS/Ridge, record {model,seed,solver,validation_mse,checkpoint} instead of fake
epochs; choose any model-specific hyperparameters using validation data only.
solver is a nonempty description of the ACTUAL implementation (library, solver
and any regularization), e.g. "sklearn LinearRegression (dense SVD)". It is not
an enum and need not equal protocol.training.optimizer. Use the same description
in evidence and the solver stdout record. Never relabel a different fitting
algorithm as OLS merely to satisfy a schema. Source review checks the actual
method, and author/paper differences remain visible.
The paper-only branch honors explicit paper_choices and documents framework defaults for unspecified details, without consulting author artifacts. The author-reference branch preserves the actual author model, including operations that differ from paper text, and documents those differences with paper and source locations in implementation.md. Only shared experimental controls override its original settings. Do not remove biases or shift indices to force agreement with a paper interpretation. Neither branch may substitute an unrelated method.

Required execution logging (host checks these against training-evidence.json):
During actual training print one flushed JSON line to STDOUT per epoch, containing
{"event":"epoch","model":"Method","seed":42,"epoch":1,
 "learning_rate":0.001,"validation_mse":0.5,"train_windows":100,
 "validation_windows":50}. Values must come from that executed epoch, not a
later replay of the evidence file. Record actual window counts (all eligible
training/validation windows, including final partial batches). Use exactly the
same numeric values in epoch evidence and stdout. Diagnostics may use stderr.
Closed-form solvers instead print one {event:"solver",model,seed,solver,
validation_mse,train_windows,validation_windows} JSON record.
Save selected epoch/solver, seed and validation score alongside weights INSIDE
checkpoint metadata, so reviewers can compare the loaded checkpoint with the
selection record. A separate candidate evidence file alone is insufficient.
