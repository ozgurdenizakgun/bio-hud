from __future__ import annotations

import numpy as np
import pytest
from conftest import face_colors, run_engine

from bio_hud.config import DspConfig, Status, StressConfig
from bio_hud.dsp.rppg_engine import Baseline, PulseAnalyzer, RppgEngine, StressModel

TIME = np.arange(360) / 30


@pytest.mark.parametrize("bpm", [50, 65, 80, 110, 150])
@pytest.mark.parametrize("skin", ["light", "medium"])
def test_rate_is_right(bpm, skin):
    last = run_engine(*face_colors(bpm, skin=skin))[-1]
    assert last.bpm == pytest.approx(bpm, abs=3)


@pytest.mark.parametrize("bpm", [50, 65, 80, 110])
def test_weak_pulse_of_dark_skin_is_withheld_rather_than_wrong(bpm):
    """Known limit: slow pulses on dark skin are often not shown at all."""
    for seed in range(4):
        for snapshot in run_engine(*face_colors(bpm, skin="dark", seed=seed)):
            assert snapshot.bpm is None or snapshot.bpm == pytest.approx(bpm, abs=10)


@pytest.mark.parametrize("fps", [15, 24, 30])
def test_rate_survives_slow_cameras(fps):
    assert run_engine(*face_colors(75, fps=fps))[-1].bpm == pytest.approx(75, abs=3)


@pytest.mark.parametrize("bpm", [50, 75, 110])
@pytest.mark.parametrize("flicker,noise", [(0.1, 0.1), (0.02, 0.5), (0.02, 1.0)])
def test_bad_light_gives_the_right_rate_or_none(bpm, flicker, noise):
    for seed in range(4):
        for snapshot in run_engine(*face_colors(bpm, flicker=flicker, noise=noise, seed=seed)):
            assert snapshot.bpm is None or snapshot.bpm == pytest.approx(bpm, abs=8)


def test_movement_is_bridged_and_reported():
    times, colors = face_colors(70, seconds=40)
    moving = (times > 25) & (times < 25.5)
    colors[moving] *= 1.2
    assert run_engine(times, colors, moving)[-1].bpm == pytest.approx(70, abs=3)
    always = times > 22
    last = run_engine(times, colors, always)[-1]
    assert last.rejection == "motion"
    assert last.bpm is None


def test_one_lucky_window_is_not_shown():
    snapshots = run_engine(*face_colors(70, seconds=12))
    first = next(s for s in snapshots if s.bpm is not None)
    assert first.timestamp >= DspConfig().warmup_s + 1.0
    assert any(s.rejection == "unconfirmed" for s in snapshots)


def test_noise_rarely_passes_as_a_pulse():
    shown = total = 0
    for seed in range(20):
        noise = np.array([170, 120, 95]) + np.random.default_rng(seed).normal(0, 0.3, (600, 3))
        for snapshot in run_engine(np.arange(600) / 30, noise):
            if snapshot.calibration >= 1:
                total += 1
                shown += snapshot.measured_at == snapshot.timestamp
    assert shown / total < 0.03


def estimate(rate_hz: float, fundamental: float, second: float, phase: float = 0.0):
    wave = fundamental * np.cos(2 * np.pi * rate_hz * TIME)
    wave += second * np.cos(4 * np.pi * rate_hz * TIME + phase)
    return PulseAnalyzer(DspConfig()).estimate(wave / wave.std())


def test_half_rate_peak_is_never_accepted():
    """A true 100 BPM whose alternate beats differ has its spectral peak at 50."""
    for true_bpm in (100, 120, 150):
        for half in (1.0, 1.1, 1.2):
            result = estimate(true_bpm / 120, half, 1.0)
            assert result.ambiguous or result.bpm == pytest.approx(true_bpm, rel=0.05)


def test_double_rate_peak_is_resolved_to_the_beats():
    result = estimate(1.0, 0.7, 0.8, -0.8)
    assert result.ambiguous or result.bpm == pytest.approx(60, rel=0.05)


def test_ordinary_second_wave_is_not_a_conflict():
    for bpm in (50, 60, 80, 100):
        result = estimate(bpm / 60, 1.0, 0.35, -0.8)
        assert result.consistent
        assert not result.ambiguous
        assert result.bpm == pytest.approx(bpm, rel=0.03)


def test_one_hrv_reading_cannot_set_the_baseline():
    model = StressModel(StressConfig())
    model.observe(70, 90, 0.2)
    for _ in range(400):
        model.observe(70, None, 0.2)
    assert model.baseline == Baseline(70, None)
    # A low HRV must not raise the score while there is nothing to compare it with.
    assert model.score(70, 20) == 0


def test_hrv_baseline_completes_later_from_calm_readings_only():
    model = StressModel(StressConfig())
    for _ in range(310):
        model.observe(70, None, 0.2)
    for _ in range(200):
        model.observe(95, 15, 0.2)
    assert model.baseline.rmssd is None
    for _ in range(160):
        model.observe(71, 40, 0.2)
    assert model.baseline == Baseline(70, 40)


def test_no_score_before_the_calm_minute_is_complete():
    snapshots = run_engine(*face_colors(72, seconds=80))
    early = next(s for s in snapshots if s.bpm is not None)
    assert early.stress is None
    assert early.status is Status.CALIBRATING
    assert snapshots[-1].status is Status.OPTIMAL
    assert snapshots[-1].baseline_bpm == pytest.approx(72, abs=3)


def test_saved_baseline_is_used_at_once():
    last = run_engine(*face_colors(100, seconds=15), baseline=Baseline(65, 40))[-1]
    assert last.stress >= 50
    assert last.baseline_bpm == 65


def shown(snapshots) -> float:
    return np.mean([s.bpm is not None for s in snapshots if s.timestamp > 5])


def test_weak_pulse_is_found_by_adding_up_evidence():
    """Every single window of this signal is too noisy to be accepted alone."""
    shares = []
    for bpm in (60, 78, 100):
        for seed in range(2):
            snapshots = run_engine(*face_colors(bpm, seconds=60, noise=0.8, seed=seed))
            shares.append(shown(snapshots))
            for snapshot in snapshots:
                assert snapshot.bpm is None or snapshot.bpm == pytest.approx(bpm, abs=8)
    assert np.mean(shares) > 0.45


def test_pulse_survives_regular_movement():
    times, colors = face_colors(72, seconds=60, noise=0.5)
    moving = times % 7 < 1.3
    colors[moving] *= 1.1
    assert shown(run_engine(times, colors, moving)) > 0.6


def test_lasting_noise_does_not_add_up_to_a_pulse():
    shares = []
    for seed in range(10):
        noise = np.random.default_rng(seed + 100).normal(0, 0.5, (1800, 3))
        shares.append(shown(run_engine(np.arange(1800) / 30, np.array([170, 120, 95]) + noise)))
    assert np.mean(shares) < 0.03


def test_evidence_is_dropped_when_the_face_leaves():
    times, colors = face_colors(70, seconds=30, noise=0.5)
    engine = RppgEngine(DspConfig(), StressConfig())
    for index, time in enumerate(times):
        engine.add_sample(time, colors[index], False)
        if index % 30 == 0:
            engine.process(time)
    assert engine._tracker.estimate()[1] > 0.5
    engine.process(times[-1] + 11)
    assert engine._tracker.estimate()[1] < 0.15


def test_second_projection_finds_pulses_that_pos_alone_misses():
    shares = []
    for bpm in (65, 78, 95):
        for seed in range(3):
            snapshots = run_engine(*face_colors(bpm, seconds=60, noise=1.0, seed=seed))
            shares.append(shown(snapshots))
            for snapshot in snapshots:
                assert snapshot.bpm is None or snapshot.bpm == pytest.approx(bpm, abs=8)
    assert np.mean(shares) > 0.5
