from __future__ import annotations

import numpy as np
import pytest
from conftest import face_colors
from scipy.signal import lfilter

from bio_hud.config import DspConfig, StressConfig
from bio_hud.dsp.rppg_engine import RppgEngine
from bio_hud.vision.screen_light import linear_rgb


def watch_video(bpm: float, strength: float, use_filter: bool, seed: int = 0):
    """A face lit by a colourful moving picture, seen 80 ms late."""
    random = np.random.default_rng(seed + 50)
    times, face = face_colors(bpm, seconds=30, seed=seed, noise=0.2)
    clock = np.arange(0, 31, 1 / 30)
    wander = lfilter([1], [1, -0.93], random.normal(0, 0.06, (len(clock), 3)), axis=0)
    screen = 0.45 + np.clip(wander, -0.4, 0.5)

    def shown(moments):
        return screen[np.clip(np.searchsorted(clock, moments) - 1, 0, len(clock) - 1)]

    face = face * (1 + strength * shown(times - 0.08) * np.array([0.8, 1.0, 1.2]))
    reference = shown(times - 0.02)
    engine, snapshots, last = RppgEngine(DspConfig(), StressConfig()), [], -1.0
    for index, time in enumerate(times):
        engine.add_sample(time, face[index], False, reference[index] if use_filter else None)
        if time - last >= 0.2:
            snapshots.append(engine.process(time))
            last = time
    return [s for s in snapshots if s.timestamp > 14]


def fresh(snapshots) -> float:
    return np.mean([s.measured_at == s.timestamp for s in snapshots])


@pytest.mark.parametrize("bpm", [60, 72, 90])
def test_video_light_is_removed(bpm):
    filtered = watch_video(bpm, 0.15, True)
    assert fresh(watch_video(bpm, 0.15, False)) < 0.2
    assert fresh(filtered) > 0.9
    assert all(abs(s.bpm - bpm) < 5 for s in filtered if s.bpm is not None)


def test_filter_does_no_harm_when_the_screen_does_not_light_the_face():
    for seed in range(3):
        snapshots = watch_video(72, 0.0, True, seed)
        assert fresh(snapshots) > 0.95
        assert snapshots[-1].bpm == pytest.approx(72, abs=2)


def test_light_is_linear_not_encoded():
    grey = np.full((16, 16, 4), 128.0)
    assert linear_rgb(grey) == pytest.approx([0.2159] * 3, abs=0.001)
    red = np.zeros((16, 16, 4))
    red[..., 2] = 255
    assert linear_rgb(red) == pytest.approx([1, 0, 0])
