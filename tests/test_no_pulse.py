"""Without a readable pulse the app must stay useful and honest."""

from __future__ import annotations

import csv
import stat

import numpy as np
import pytest
from conftest import face_colors

from bio_hud.config import DspConfig, Status, StressConfig
from bio_hud.dsp.rppg_engine import BiometricSnapshot, RppgEngine
from bio_hud.dsp.signal_recorder import SignalRecorder
from bio_hud.ui import plain_text
from bio_hud.vision.appearance_posture import AppearanceSnapshot


def test_last_reading_stays_with_its_age_but_is_not_scored():
    times, colors = face_colors(70, seconds=20)
    engine = RppgEngine(DspConfig(), StressConfig())
    for index, time in enumerate(times):
        engine.add_sample(time, colors[index], False)
        if index % 6 == 0:
            engine.process(time)
    later = engine.process(times[-1] + 120)
    assert later.bpm is None
    assert later.stress is None
    assert later.last_bpm == pytest.approx(70, abs=3)
    assert later.last_age_s == pytest.approx(120, abs=1)
    assert engine.process(times[-1] + 1000).last_bpm is None


def test_cards_show_the_age_of_an_old_reading():
    snapshot = BiometricSnapshot(
        0.0, Status.CALIBRATING, calibration=1.0, last_bpm=74.0, last_age_s=240, rejection="weak"
    )
    pulse = plain_text.insights(snapshot, AppearanceSnapshot(), 0.6)[0]
    assert pulse.value == "74 atım/dk (4 dk önce)"


def test_recording_has_numbers_only_and_is_private(tmp_path):
    path = tmp_path / "signal.csv"
    recorder = SignalRecorder(path, seconds=2)
    colors = {"forehead": np.array([1.0, 2.0, 3.0]), "background": np.zeros(3)}
    done = [recorder.add(t / 30, False, (60, 1, 2), colors, None) for t in range(61)]
    assert done == [False] * 60 + [True]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 61
    assert rows[0]["forehead_g"] == "2.00000"
    assert rows[0]["left_cheek_r"] == rows[0]["screen_r"] == ""
