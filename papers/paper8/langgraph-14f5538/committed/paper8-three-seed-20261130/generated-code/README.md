# Independent PatchTST

In an offline container with the given /inputs files and installed Python dependencies:

```
python train.py --smoke
python train.py
```

The first command tests one training batch, writing smoke-results.json, and tests checkpoint loading and inference on training windows. The second trains with the active seed from protocol.json, performs validation checkpoint selection, then exports output/PatchTST.npy and training-results.json. It writes best-PatchTST.pt and training.log. Each invocation is a single independent run; the host supplies a different active seed in each fresh container.

After training, replay.json declares the files and exact inference command needed to regenerate the test predictions in a fresh container. The inference command reads the input dataset and protocol and does not train. Predictions are in standardized units and ordered by target start.
