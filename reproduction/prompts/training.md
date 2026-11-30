
EXECUTION CONTRACT (supersedes requests above to train now):
Implement the method and its training and inference entrypoints. Do not run full
training in this coding session. Write training.json with exactly two keys:
{"smoke_argv":["python","train.py","--smoke"],"train_argv":["python","train.py"]}.
Both commands run later in fresh offline containers with /workspace writable and
only the same /inputs mounted read-only. No author repository will be mounted;
copy any required author dependencies into your workspace now.
The smoke command must exercise loading, the model forward pass, a loss and an
optimizer step on a small TRAINING batch. Write smoke-results.json with finite
numeric loss and prediction_shape [batch, horizon, features], with batch > 0.
The full training command must follow the frozen protocol and produce all
checkpoints, predictions and logs required above. It must also write
training-results.json with finite numeric final_loss. Write replay.json now,
listing checkpoint files that will exist after training. Do not use test data
in smoke tests or training selection. Record architecture and interfaces in
implementation.md. These declarations and smoke records do not prove fidelity;
source reviews and trusted evaluation are performed separately.
For model-specific hyperparameters not fixed by the protocol, preserve the
paper's explicit selection procedures. If the paper uses validation-based
search, implement that search in the full training command and save the chosen
configuration with the checkpoint for replay. If the exact candidate grid is
unspecified, document a nontrivial grid as an assumption; a fixed value alone
does not implement search. Never use test results for hyperparameter selection.
For AUTHOR mode also write modifications.json as a list of objects with keys
path, category (compatibility or experimental_validity), reason, patch. The patch
is a workspace-relative unified diff file. Record every adaptation; if none, [].

The host invokes train_argv THREE times in separate fresh workspaces. Each run
receives /inputs/protocol.json with a different active seed in protocol["seed"].
Read that seed at runtime and seed Python, NumPy, PyTorch and data-loader RNGs
before model initialization or shuffling. Never hardcode a seed, loop over seeds
yourself, reuse trained checkpoints, or average predictions. Train all models
once per invocation. The host replays each checkpoint and averages the three
independently evaluated MSE/MAE values using the same seeds in both modes.
