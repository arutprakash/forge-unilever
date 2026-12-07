import numpy as np


def forecast(window, weights, bias):
    """Map [lookback, channels] to [horizon, channels]."""
    x = np.asarray(window, dtype=np.float64)
    if x.shape != (weights.shape[2], weights.shape[0]) or not np.isfinite(x).all():
        raise ValueError('invalid window shape or non-finite value')
    return np.einsum('cl,chl->hc', x.T, weights, optimize=True) + bias.T


def windows_for_channel(series, lookback, horizon, first_target, end_target):
    """All stride-one contexts whose entire target lies in [first_target, end_target)."""
    start = max(lookback, first_target)
    count = end_target - horizon - start + 1
    if count <= 0:
        raise ValueError('split has no eligible windows')
    windows = np.lib.stride_tricks.sliding_window_view(series, lookback + horizon)
    block = windows[start-lookback:start-lookback+count]
    return block[:, :lookback], block[:, lookback:]
