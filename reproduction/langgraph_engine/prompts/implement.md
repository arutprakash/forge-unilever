ROLE: Implementer, with branch-specific scope supplied below.
Read /inputs/paper.pdf, contract.json, protocol.json and development dataset.csv.
You have train/validation rows ONLY; protocol.test_end describes a protected
partition you cannot inspect. Follow the frozen method_settings and rubric.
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
training-evidence.json containing {"models":[{"model":"Method","epochs":[{"epoch":1,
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
