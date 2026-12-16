"""The wired-up controller, without camera, network or real volume."""

from __future__ import annotations

import os
import time
from dataclasses import replace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from bio_hud import main
from bio_hud.ai.tactical_commander import Directive
from bio_hud.config import AiConfig, AiSharing, AppConfig, Status, StorageConfig
from bio_hud.context.window_watcher import WindowContext
from bio_hud.dsp.rppg_engine import BiometricSnapshot
from bio_hud.storage.settings import UserSettings
from bio_hud.ui import settings_page
from bio_hud.vision.appearance_posture import AppearanceSnapshot


@pytest.fixture(scope="session")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def controller(app, tmp_path):
    config = AppConfig(
        storage=StorageConfig(db_path=tmp_path / "test.db"),
        ai=AiConfig(api_key="test", base_url="https://provider.example"),
    )
    controller = main.BioHudController(app, config, debug=False, dashboard=False)
    controller.requests = []
    controller._commander.request = controller.requests.append
    controller.spoken = []
    controller._voice.find = lambda: "Yelda"
    controller._voice.say = lambda text, delay=0.0: controller.spoken.append(text)
    yield controller
    controller._database.close()


def reading(status=Status.OPTIMAL, **values):
    now = time.perf_counter()
    defaults = {"bpm": 70, "stress": 5, "measured_at": now, "baseline_bpm": 68, "confidence": 0.9}
    return BiometricSnapshot(now, status, **(defaults | values))


def answer(controller, request, text="YANIT"):
    controller._on_directive(Directive(text, request.request_id, True))
    return controller._hud._directive == text


def test_reply_to_the_current_situation_is_shown(controller):
    controller._on_worker_snapshot(reading())
    assert answer(controller, controller.requests[-1])


def test_reply_is_dropped_after_the_app_changed(controller):
    controller._on_worker_snapshot(reading())
    controller._on_context(WindowContext(app="Mail"))
    assert not answer(controller, controller.requests[-1])


def test_reply_is_dropped_after_a_warning_appeared(controller):
    controller._on_worker_snapshot(reading())
    controller._on_appearance(AppearanceSnapshot(posture_alert=True))
    assert not answer(controller, controller.requests[-1])


def test_reply_to_an_older_request_is_dropped(controller):
    controller._on_worker_snapshot(reading())
    first = controller.requests[-1]
    controller._on_worker_snapshot(reading(Status.ELEVATED))
    controller._on_worker_snapshot(reading())
    assert not answer(controller, first)


def test_muting_silences_directives(controller):
    controller._toggle_mute()
    controller._on_worker_snapshot(reading())
    assert controller.requests == []
    assert "susturuldu" in controller._hud._directive
    controller._toggle_mute()
    controller._on_worker_snapshot(reading())
    assert len(controller.requests) == 1


def test_menu_and_settings_page_agree_about_the_volume(controller):
    assert not controller._volume_item.isChecked()
    controller._toggle_lower_volume()
    assert controller._volume_item.isChecked()
    assert controller._dashboard.settings_page._volume.isChecked()
    controller._dashboard.settings_page._volume.setChecked(False)
    assert not controller._volume_item.isChecked()


def test_consent_is_asked_once_per_provider(controller, monkeypatch):
    asked = []

    def agree(dialog):
        asked.append(1)
        return AiSharing(vitals=True)

    monkeypatch.setattr(settings_page.ConsentDialog, "answer", agree)
    controller.ask_consent()
    controller.ask_consent()
    assert asked == [1]
    assert controller._commander._sharing == AiSharing(vitals=True)
    ai = replace(controller._config.ai, base_url="https://other.example")
    controller._config = replace(controller._config, ai=ai)
    controller.ask_consent()
    assert asked == [1, 1]


def test_closing_the_question_shares_nothing(controller, monkeypatch):
    monkeypatch.setattr(settings_page.ConsentDialog, "answer", lambda dialog: None)
    controller.ask_consent()
    assert controller._commander._sharing == AiSharing()


def test_baseline_is_saved_and_old_one_does_not_return(controller):
    controller._on_worker_snapshot(reading())
    assert controller._settings.baseline_bpm == 68
    controller._relearn_baseline()
    controller._on_worker_snapshot(reading())
    assert controller._settings.baseline_bpm is None
    controller._on_worker_snapshot(reading(Status.CALIBRATING, stress=None, baseline_bpm=None))
    controller._on_worker_snapshot(reading(baseline_bpm=61))
    assert controller._settings.baseline_bpm == 61


def enter_flow(controller, monkeypatch):
    controller._settings.typing = True
    monkeypatch.setattr(controller._flow, "update", lambda *args: True)
    controller._flow._entered = 0.0
    controller._update_focus()


def test_flow_shrinks_the_hud_and_holds_warnings(controller, monkeypatch):
    controller._settings.voice = True
    enter_flow(controller, monkeypatch)
    controller._on_worker_snapshot(reading())
    controller._speak("posture", "Dik otur.")
    assert controller._hud._flow
    assert controller.requests == []
    assert controller.spoken == []
    controller._leave_flow()
    assert not controller._hud._flow


def test_overload_gets_through_flow(controller):
    controller._settings.voice = controller._settings.typing = True
    controller._flow._app, controller._flow._entered = "Code", time.monotonic()
    controller._on_context(WindowContext(app="Code", category="ide"))
    controller._on_worker_snapshot(reading(Status.OVERLOAD, stress=90))
    assert not controller._hud._flow
    assert len(controller.spoken) == 1
    assert controller.requests


def test_voice_is_off_by_default_and_not_repeated(controller):
    controller._speak("posture", "Dik otur.")
    assert controller.spoken == []
    controller._settings.voice = True
    controller._speak("posture", "Dik otur.")
    controller._speak("posture", "Dik otur.")
    assert controller.spoken == ["Dik otur."]


def test_posture_is_spoken_after_two_minutes(controller):
    controller._settings.voice = True
    controller._appearance = AppearanceSnapshot(posture_alert=True, posture_issue="SLOUCH")
    controller._watch_posture(1000.0)
    controller._watch_posture(1074.0)
    assert controller.spoken == []
    controller._watch_posture(1075.0)
    assert controller.spoken[0].startswith("Omuzlar")


def test_photo_is_offered_once_a_day_and_only_if_enabled(controller):
    controller._appearance = AppearanceSnapshot(face_found=True)
    controller._offer_checkin()
    assert not controller._checkin_window.isVisible()
    controller._settings.checkin = True
    controller._offer_checkin()
    assert controller._checkin_window.isVisible()
    controller._checkin_window._skip()
    controller._offer_checkin()
    assert not controller._checkin_window.isVisible()


def test_optional_features_start_off(controller):
    settings = controller._settings
    assert not any(
        (
            settings.screen_light,
            settings.typing,
            settings.voice,
            settings.focus_sound,
            settings.checkin,
        )
    )


def test_log_tells_once_a_minute_why_the_pulse_is_missing(controller, caplog):
    with caplog.at_level("INFO"):
        for index in range(300):
            snapshot = BiometricSnapshot(
                0.0, Status.CALIBRATING, rejection="weak" if index % 4 else "motion", camera_fps=30
            )
            controller._on_worker_snapshot(snapshot)
    lines = [record.message for record in caplog.records if "Signal" in record.message]
    assert lines == ["Signal: weak 75%, motion 25%; 30 fps"]


def test_hud_steps_aside_only_for_the_window_it_covers(controller, monkeypatch):
    dashboard, hud = controller._dashboard, controller._hud
    dashboard.show()
    monkeypatch.setattr(dashboard, "isActiveWindow", lambda: True)
    dashboard.move(hud.geometry().topLeft())
    controller._place_hud()
    assert not hud.isVisible()
    monkeypatch.setattr(dashboard, "isActiveWindow", lambda: False)
    controller._place_hud()
    assert hud.isVisible()
    controller._toggle_hud()
    assert not hud.isVisible()
    dashboard.hide()


def test_recording_starts_from_the_first_page_and_reports(controller):
    button = controller._dashboard.overview._record_button
    controller._camera_ok = True
    button.click()
    assert button.text().startswith("Kaydediliyor")
    controller._on_recording_done(True)
    assert button.text() == "Kayıt tamam"


def test_requested_recording_waits_for_a_face(controller):
    controller.record_when_ready()
    controller._camera_ok = True
    controller._on_safety_tick()
    assert controller._recording_since is None
    controller._appearance = AppearanceSnapshot(face_found=True)
    controller._on_safety_tick()
    assert controller._recording_since is not None


def drag(hud, dx, dy):
    handle, start = hud._handle, QPoint(50, 10)
    QTest.mousePress(handle, Qt.MouseButton.LeftButton, pos=start)
    origin = handle.mapToGlobal(start)
    target = QPointF(origin + QPoint(dx, dy))
    local = QPointF(handle.mapFromGlobal(target.toPoint()))
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        local,
        target,
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    handle.mouseMoveEvent(move)
    handle.mouseReleaseEvent(move)


def test_hud_can_be_dragged_and_remembers_its_place(controller):
    hud = controller._hud
    hud.show()
    corner = hud.pos()
    drag(hud, -120, 90)
    assert hud.pos() == corner + QPoint(-120, 90)
    assert hud._handle.pos() == hud.pos()
    saved = UserSettings.load(controller._settings_path)
    assert saved.hud_position == [hud.x(), hud.y()]
    drag(hud, 5000, 5000)
    assert hud.screen().availableGeometry().contains(hud.geometry())
    QTest.mouseDClick(hud._handle, Qt.MouseButton.LeftButton)
    assert hud.pos() == corner
    assert UserSettings.load(controller._settings_path).hud_position is None


def test_only_the_title_strip_takes_the_mouse(controller):
    hud = controller._hud
    hud.show()
    assert hud.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert not hud._handle.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert hud._handle.height() < 40
    hud.set_flow(True)
    assert not hud._handle.isVisible()
    hud.set_flow(False)
    assert hud._handle.isVisible()
    hud.hide()
    assert not hud._handle.isVisible()
