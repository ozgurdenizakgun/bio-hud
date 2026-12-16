from __future__ import annotations

import numpy as np
import pytest

from bio_hud.config import FatigueConfig, FlowConfig, Status, TypingConfig
from bio_hud.context.focus_monitor import FatigueMonitor, FlowMonitor
from bio_hud.context.typing_rhythm import TypingStats, TypingSummary
from bio_hud.dsp.rppg_engine import BiometricSnapshot
from bio_hud.ui import plain_text

TYPING = TypingSummary(keys=400, idle_s=2, error_rate=0.05, variability=0.5)
MINUTE = 60


def typed(keys: int, error_every: int, jitter: float = 0.02) -> TypingSummary:
    random = np.random.default_rng(0)
    stats, now = TypingStats(TypingConfig()), 0.0
    for index in range(keys):
        now += 0.2 + random.uniform(-jitter, jitter)
        stats.record(now, 1, int(index % error_every == 0))
    return stats.summary(now)


def test_error_rate_and_rhythm():
    steady, uneven = typed(400, 10), typed(400, 10, jitter=0.15)
    assert steady.error_rate == pytest.approx(0.1)
    assert uneven.variability > 2 * steady.variability


def test_few_keys_give_no_rates():
    assert typed(50, 10).error_rate is None


def test_thinking_pauses_do_not_count_as_uneven():
    stats, now = TypingStats(TypingConfig()), 0.0
    for index in range(300):
        now += 20 if index % 50 == 49 else 0.2
        stats.record(now, 1, 0)
    assert stats.summary(now).variability == pytest.approx(0, abs=0.01)


def test_old_keys_leave_the_window():
    stats = TypingStats(TypingConfig())
    stats.record(0, 500, 0)
    assert stats.summary(TypingConfig().window_s + 1).keys == 0


def flow_after(minutes, app="Code", category="ide", status=Status.OPTIMAL, typing=TYPING):
    monitor = FlowMonitor(FlowConfig())
    for now in range(int(minutes * MINUTE) + 1):
        monitor.update(app, category, status, typing, now)
    return monitor, now


def test_flow_needs_twenty_minutes():
    assert not flow_after(19)[0].active
    assert flow_after(20)[0].active


@pytest.mark.parametrize(
    "change",
    [
        {"category": "media"},
        {"category": "social"},
        {"status": Status.ELEVATED},
        {"typing": TypingSummary(keys=20, idle_s=2)},
        {"typing": TypingSummary(keys=400, idle_s=100)},
    ],
)
def test_no_flow_without_calm_steady_work(change):
    assert not flow_after(40, **change)[0].active


def test_short_look_elsewhere_keeps_flow_but_a_switch_ends_it():
    monitor, now = flow_after(21)
    for later in range(1, 15):
        monitor.update("Mail", "other", Status.OPTIMAL, TYPING, now + later)
    assert monitor.active
    for later in range(15, 30):
        monitor.update("Mail", "other", Status.OPTIMAL, TYPING, now + later)
    assert not monitor.active


def test_only_overload_breaks_flow_at_once():
    monitor, now = flow_after(21)
    assert monitor.update("Code", "ide", Status.ELEVATED, TYPING, now + 1)
    assert not monitor.update("Code", "ide", Status.OVERLOAD, TYPING, now + 2)


def test_flow_ends_when_typing_stops_and_after_ninety_minutes():
    monitor, now = flow_after(21)
    assert not monitor.update("Code", "ide", Status.OPTIMAL, TypingSummary(400, 181), now + 1)
    assert not flow_after(20 + 91)[0].active


def vitals(rmssd=40.0, bpm=70.0, status=Status.OPTIMAL):
    return BiometricSnapshot(
        0.0, status, bpm=bpm, rmssd=rmssd, baseline_bpm=68.0, baseline_rmssd=40.0
    )


def fatigue_after_three_minutes(error_rate, snapshot, samples=(0.06, 0.06, 0.06)):
    monitor = FatigueMonitor(FatigueConfig(), list(samples))
    typing = TypingSummary(400, 1, error_rate, 0.5)
    return next((a for a in (monitor.update(typing, snapshot, t) for t in range(181)) if a), None)


def test_fatigue_needs_both_typing_and_body():
    assert fatigue_after_three_minutes(0.09, vitals(rmssd=30)).hrv_dropped
    assert fatigue_after_three_minutes(0.09, vitals(rmssd=39)) is None
    assert fatigue_after_three_minutes(0.06, vitals(rmssd=20)) is None


def test_fatigue_uses_the_pulse_only_without_hrv_and_says_so():
    alert = fatigue_after_three_minutes(0.09, vitals(rmssd=None, bpm=78))
    assert not alert.hrv_dropped
    assert "HRV" not in plain_text.fatigue_text(alert, False)
    assert "HRV" not in plain_text.spoken_fatigue(alert)
    assert fatigue_after_three_minutes(0.09, vitals(rmssd=None, bpm=70)) is None


def test_no_fatigue_before_the_normal_is_learned():
    assert fatigue_after_three_minutes(0.3, vitals(rmssd=10), samples=(0.06,)) is None


def test_tiny_rates_are_not_a_rise():
    assert fatigue_after_three_minutes(0.015, vitals(rmssd=10), samples=(0.01,) * 3) is None


def test_normal_is_learned_from_calm_windows_only():
    monitor = FatigueMonitor(FatigueConfig(), [])
    for now in range(0, 31 * MINUTE, 10):
        monitor.update(TYPING, vitals(status=Status.ELEVATED), now)
    assert monitor.samples == []
    for now in range(31 * MINUTE, 62 * MINUTE, 10):
        monitor.update(TYPING, vitals(), now)
    assert monitor.baseline == 0.05


def test_fatigue_text_fits_the_hud():
    alert = fatigue_after_three_minutes(0.2, vitals(rmssd=20))
    assert len(plain_text.fatigue_text(alert, False)) <= 64


def test_speech_names_only_what_was_measured():
    from bio_hud.vision.appearance_posture import AppearanceSnapshot

    calm = AppearanceSnapshot()
    assert "HRV" not in plain_text.spoken_overload(vitals(rmssd=None), calm)
    assert "Omuzlar" not in plain_text.spoken_overload(vitals(), calm)
    slouch = AppearanceSnapshot(posture_alert=True, posture_issue="SLOUCH")
    text = plain_text.spoken_overload(vitals(rmssd=20), slouch)
    assert "HRV düştü" in text
    assert "Omuzlar çöktü" in text
