# Independent forecasting implementation

Run the training-only smoke test with `python train.py --smoke`. It writes `smoke-results.json` and uses only training rows. Run the complete closed-form fit, validation selection, and test prediction with:

```sh
python train.py
```

This writes `OLS.pt`, `OLS_IN.pt`, predictions in `output/`, `training.log`, and `training-results.json`. The input files must be mounted at `/inputs`. `replay.json` describes independent inference commands after the checkpoints have been generated. NumPy, pandas, SciPy, and CPU PyTorch are required. Thread counts are set to one in the entrypoints.
