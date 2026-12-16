from __future__ import annotations

import time

import pytest

from bio_hud.actuators.interventions import AudioDucker, InterventionManager
from bio_hud.config import InterventionConfig, Status

CONFIG = InterventionConfig()


class FakeDucker:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def duck(self) -> None:
        self.calls.append("duck")

    def restore(self) -> None:
        self.calls.append("restore")


@pytest.fixture
def ducker():
    return FakeDucker()


@pytest.fixture
def alerts():
    return []


@pytest.fixture
def manager(ducker, alerts, clock):
    return InterventionManager(CONFIG, ducker, lambda: alerts.append(1), clock, audio_enabled=True)


def test_volume_is_untouched_by_default(ducker, alerts, clock):
    manager = InterventionManager(CONFIG, ducker, lambda: alerts.append(1), clock)
    manager.update(Status.OVERLOAD)
    assert alerts == [1]
    assert ducker.calls == []


@pytest.mark.parametrize("lost", [Status.NO_TARGET, Status.CALIBRATING])
def test_losing_the_pulse_restores_the_volume(manager, ducker, clock, lost):
    manager.update(Status.OVERLOAD)
    clock.now = CONFIG.signal_lost_s - 1
    manager.update(lost)
    assert ducker.calls == ["duck"]
    clock.now = CONFIG.signal_lost_s
    manager.update(lost)
    assert ducker.calls == ["duck", "restore"]


def test_silence_from_the_camera_restores_the_volume(manager, ducker, clock):
    manager.update(Status.OVERLOAD)
    clock.now = CONFIG.signal_lost_s
    manager.tick()
    assert ducker.calls == ["duck", "restore"]


def test_volume_never_stays_down_longer_than_the_limit(manager, ducker, clock):
    manager.update(Status.OVERLOAD)
    while clock.now < CONFIG.max_active_s:
        clock.now += 1
        manager.update(Status.ELEVATED)
    assert ducker.calls == ["duck", "restore"]


def test_recovery_restores_after_thirty_calm_seconds(manager, ducker, clock):
    manager.update(Status.OVERLOAD)
    for clock.now in range(1, 32):
        manager.update(Status.OPTIMAL)
    assert ducker.calls == ["duck", "restore"]


def test_muting_restores_and_silences_for_an_hour(manager, ducker, alerts, clock):
    manager.update(Status.OVERLOAD)
    manager.mute(3600)
    assert ducker.calls == ["duck", "restore"]
    for clock.now in (100, 3000):
        manager.update(Status.OPTIMAL)
        manager.update(Status.OVERLOAD)
    assert alerts == [1]
    clock.now = 3601
    manager.update(Status.OPTIMAL)
    manager.update(Status.OVERLOAD)
    assert alerts == [1, 1]


def test_excluded_application_is_left_alone(manager, ducker, alerts):
    manager.set_blocked(True)
    manager.update(Status.OVERLOAD)
    assert (alerts, ducker.calls) == ([], [])


def test_turning_the_option_off_restores(manager, ducker):
    manager.update(Status.OVERLOAD)
    manager.set_audio_enabled(False)
    assert ducker.calls == ["duck", "restore"]


class FlakyVolume:
    def __init__(self) -> None:
        self.level = 75
        self.failures = 0

    def get(self):
        if self.failures:
            self.failures -= 1
            return None
        return self.level

    def set(self, level: int) -> None:
        self.level = level


def test_restore_survives_a_failed_volume_read():
    volume = FlakyVolume()
    config = InterventionConfig(duck_duration_s=0.05, restore_duration_s=0.05)
    ducker = AudioDucker(config, volume)
    ducker.start()
    ducker.duck()
    time.sleep(0.4)
    assert volume.level == 20
    volume.failures = 2
    ducker.stop()
    assert volume.level == 75
