# TimeBase experiment

Run `python train.py --smoke` for a training-only smoke test. Run `python train.py` for the full validation search, checkpoint selection and test prediction. The latter writes `best_TimeBase.pt`, `output/TimeBase.npy`, `training.log`, and `training-results.json`. It reads the seed and controls from `/inputs/protocol.json` at runtime. The replay command and its source/checkpoint inventory are declared in `replay.json`.

Dependencies: Python, PyTorch, NumPy and pandas. The input dataset and protocol must be mounted at `/inputs/dataset.csv` and `/inputs/protocol.json`.
