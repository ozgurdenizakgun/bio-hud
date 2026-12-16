"""Synthetic pulse signals shared by the tests."""

from __future__ import annotations

import numpy as np
import pytest

from bio_hud.config import DspConfig, StressConfig
from bio_hud.dsp.rppg_engine import Baseline, BiometricSnapshot, RppgEngine

FPS = 30.0
# Mean camera RGB of lighter to darker skin, with a pulse that weakens as melanin
# absorbs more light. A simulation: it cannot replace measurements on people.
SKIN = {
    "light": ((200, 150, 125), 0.006),
    "medium": ((160, 110, 85), 0.0045),
    "dark": ((85, 55, 42), 0.003),
}


def face_colors(
    bpm: float,
    seconds: float = 30.0,
    skin: str = "light",
    noise: float = 0.1,
    fps: float = FPS,
    flicker: float = 0.02,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return frame times and mean RGB of a face with a pulse under drifting light."""
    random = np.random.default_rng(seed)
    times = np.arange(0, seconds, 1 / fps) + random.normal(0, 0.1 / fps, int(seconds * fps))
    times.sort()
    phase = 2 * np.pi * bpm / 60 * times + 0.15 * np.sin(2 * np.pi * 0.25 * times)
    pulse = np.cos(phase) + 0.35 * np.cos(2 * phase - 0.8)
    light = 1 + flicker * np.sin(2 * np.pi * 0.12 * times)
    base, strength = SKIN[skin]
    absorbed = 1 - strength * pulse[:, None] * np.array([0.33, 0.77, 0.53])
    colors = np.array(base) * light[:, None] * absorbed
    return times, colors + random.normal(0, noise, colors.shape)


def run_engine(
    times: np.ndarray,
    colors: np.ndarray,
    moving: np.ndarray | None = None,
    baseline: Baseline | None = None,
) -> list[BiometricSnapshot]:
    engine = RppgEngine(DspConfig(), StressConfig(), baseline)
    snapshots, last = [], -1.0
    for index, (time, color) in enumerate(zip(times, colors)):
        engine.add_sample(time, color, bool(moving is not None and moving[index]))
        if time - last >= 0.2:
            snapshots.append(engine.process(time))
            last = time
    return snapshots


@pytest.fixture
def clock():
    class Clock:
        now = 0.0

        def __call__(self) -> float:
            return self.now

    return Clock()
