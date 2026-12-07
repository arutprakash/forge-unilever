# TimeBase experiment

Run `python train.py` in /workspace to train all six paper-specified orthogonal-loss candidates, select by validation MSE, save best_TimeBase.pt, generate output/TimeBase.npy, training.log, and training-results.json. Runs on one CPU thread. `python train.py --smoke` performs one optimizer step using training data only and writes smoke-results.json. It also writes a temporary smoke-checkpoint.pt for the validation-only inference check; this is not the trained model.

After training, replay with the command in replay.json. Dependencies are Python 3.11, numpy, pandas, and PyTorch; no external model packages are used. All paths in replay.json are relative to /workspace.
