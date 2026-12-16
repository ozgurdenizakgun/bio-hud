"""Removes monitor light from the face colour, with the screen colour as reference."""

from __future__ import annotations

import numpy as np

# Camera pictures arrive up to a few frames after the screen changed.
_LAGS = range(-1, 6)
_RIDGE = 1e-3
# Standard deviation of linear screen light below which nothing needs removing.
_MIN_CHANGE = 0.004


def cancel_screen_light(face: np.ndarray, screen: np.ndarray) -> np.ndarray:
    """Return `face` (samples, 3) without the part that follows `screen` (samples, 3).

    The filter is fitted by least squares on the whole window instead of step by step
    (LMS): the window is recomputed for every reading anyway, and the exact fit leaves
    less light behind than an adapting one that is always a little late.
    """
    if screen.std(axis=0).max() < _MIN_CHANGE or face.min() <= 0:
        return face
    samples = len(screen)
    index = np.arange(samples)
    delayed = np.hstack([screen[np.clip(index - lag, 0, samples - 1)] for lag in _LAGS])
    delayed -= delayed.mean(axis=0)
    gram = delayed.T @ delayed
    gram += _RIDGE * np.trace(gram) / len(gram) * np.eye(len(gram))
    # Light adds up, but relative to a steady level the logarithm is close to linear.
    level = np.log(face)
    weights = np.linalg.solve(gram, delayed.T @ (level - level.mean(axis=0)))
    return np.exp(level - delayed @ weights)
