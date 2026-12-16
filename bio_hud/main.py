"""Entry point: command line, worker threads and application lifecycle."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import logging
import os
import signal
import sqlite3
import sys
import threading
import time
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Optional

import cv2
from PyQt6.QtCore import QObject, QPoint, QPointF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from bio_hud import __version__
from bio_hud.actuators.focus_sound import FocusSound
from bio_hud.actuators.interventions import AudioDucker, InterventionManager
from bio_hud.actuators.voice import Voice
from bio_hud.ai.care_advisor import CareAdvisor, CareService
from bio_hud.ai.tactical_commander import Directive, TacticalCommander, Telemetry
from bio_hud.config import AppConfig, Status
from bio_hud.context.break_monitor import BreakMonitor
from bio_hud.context.focus_monitor import FatigueAlert, FatigueMonitor, FlowMonitor
from bio_hud.context.typing_rhythm import TypingRhythm, TypingSummary
from bio_hud.context.window_watcher import WindowContext, WindowWatcher
from bio_hud.dsp.rppg_engine import Baseline, BiometricSnapshot, RppgEngine
from bio_hud.dsp.signal_recorder import SignalRecorder
from bio_hud.storage.checkins import CheckInStore
from bio_hud.storage.longitudinal_db import LongitudinalDatabase, SessionSnapshot
from bio_hud.storage.settings import UserSettings
from bio_hud.ui import plain_text
from bio_hud.ui.breathing_window import BreathingWindow
from bio_hud.ui.checkin_window import CheckInWindow
from bio_hud.ui.dashboard_window import DiagnosticsDashboard
from bio_hud.ui.debug_window import DebugFrame, DebugWindow, draw_overlay
from bio_hud.ui.guide_window import GuideWindow
from bio_hud.ui.hud_overlay import HudOverlay
from bio_hud.ui.settings_page import ConsentDialog
from bio_hud.vision.appearance_posture import AppearancePostureAnalyzer, AppearanceSnapshot
from bio_hud.vision.checkin import CheckInCapture, CheckInState
from bio_hud.vision.face_tracker import FaceObservation, FaceTracker
from bio_hud.vision.lighting_guard import LightingGuard
from bio_hud.vision.screen_light import ScreenLight, has_permission, request_permission

log = logging.getLogger("bio_hud")

_MAX_FAILED_READS = 30
# macOS gives secondary threads 512 KB, which OpenBLAS overruns inside filtfilt.
_WORKER_STACK_BYTES = 16 * 1024 * 1024


class BiometricWorker(QThread):
    """Camera capture, all vision and DSP. The camera lives only in `run`."""

    snapshot_ready = pyqtSignal(object)
    appearance_ready = pyqtSignal(object)
    frame_ready = pyqtSignal(object)
    camera_state = pyqtSignal(bool)
    # (mirrored preview, CheckInState) while a check-in runs.
    checkin_ready = pyqtSignal(object, object)
    # A signal recording ended; False if it could not be saved.
    recording_done = pyqtSignal(bool)

    def __init__(
        self,
        config: AppConfig,
        emit_frames: bool,
        posture_reference_ipd: Optional[float],
        baseline: Optional[Baseline],
        cosmetics: bool,
        screen_light: ScreenLight,
    ) -> None:
        super().__init__()
        self._config = config
        self._emit_frames = emit_frames
        self._posture_reference_ipd = posture_reference_ipd
        self._baseline = baseline
        # Plain bool: written by the GUI thread, read once per frame.
        self._cosmetics = cosmetics
        self._screen_light = screen_light
        self._checkin = threading.Event()
        self._record = threading.Event()
        self._paused = threading.Event()
        self._relearn = threading.Event()
        self._recalibrate = threading.Event()
        self._stop_event = threading.Event()
        self.setStackSize(_WORKER_STACK_BYTES)

    def stop(self) -> None:
        self._stop_event.set()

    def set_paused(self, paused: bool) -> None:
        """Pausing releases the camera, so its indicator light goes out."""
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    def recalibrate_posture(self) -> None:
        self._recalibrate.set()

    def relearn_baseline(self) -> None:
        self._relearn.set()

    def set_cosmetics(self, enabled: bool) -> None:
        self._cosmetics = enabled

    def start_recording(self) -> None:
        self._record.set()

    def set_checkin(self, active: bool) -> None:
        if active:
            self._checkin.set()
        else:
            self._checkin.clear()

    def run(self) -> None:
        tracker: Optional[FaceTracker] = None
        try:
            tracker = FaceTracker(self._config.vision)
            engine = RppgEngine(self._config.dsp, self._config.stress, self._baseline)
            analyzer = AppearancePostureAnalyzer(
                self._config.appearance, self._posture_reference_ipd
            )
            while not self._stop_event.is_set():
                if self._paused.is_set():
                    self._stop_event.wait(0.1)
                    continue
                self._capture_session(tracker, engine, analyzer)
                if self._paused.is_set():
                    continue
                self._stop_event.wait(self._config.vision.camera_retry_s)
        except Exception:
            log.exception("Biometric worker stopped")
            self.camera_state.emit(False)
        finally:
            if tracker is not None:
                tracker.close()

    def _capture_session(
        self, tracker: FaceTracker, engine: RppgEngine, analyzer: AppearancePostureAnalyzer
    ) -> None:
        """Run until stopped or the camera fails; always release the camera."""
        vision = self._config.vision
        capture = cv2.VideoCapture(vision.camera_index)
        try:
            if not capture.isOpened():
                self.camera_state.emit(False)
                return
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, vision.frame_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, vision.frame_height)
            capture.set(cv2.CAP_PROP_FPS, vision.requested_fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._capture_loop(capture, tracker, engine, analyzer)
        finally:
            capture.release()

    def _capture_loop(
        self,
        capture: cv2.VideoCapture,
        tracker: FaceTracker,
        engine: RppgEngine,
        analyzer: AppearancePostureAnalyzer,
    ) -> None:
        lighting_guard = LightingGuard(self._config.lighting)
        failures = 0
        connected = False
        next_update = 0.0
        checkin: Optional[CheckInCapture] = None
        recorder: Optional[SignalRecorder] = None
        while not self._stop_event.is_set() and not self._paused.is_set():
            ok, frame = capture.read()
            timestamp = time.perf_counter()
            if not ok or frame is None:
                failures += 1
                if failures >= _MAX_FAILED_READS:
                    self.camera_state.emit(False)
                    self.snapshot_ready.emit(engine.process(timestamp))
                    return
                self._stop_event.wait(0.03)
                continue
            failures = 0
            if not connected:
                connected = True
                self.camera_state.emit(True)

            observation = tracker.process(frame, timestamp)
            if observation.face_found:
                engine.add_sample(
                    timestamp,
                    observation.mean_rgb,
                    observation.motion_corrupted,
                    self._screen_light.latest(),
                )
            if self._record.is_set():
                self._record.clear()
                recorder = SignalRecorder(signal_path(self._config))
            if recorder is not None and observation.face_found:
                recorder = self._record_signal(recorder, tracker, frame, observation, timestamp)
            if self._recalibrate.is_set():
                self._recalibrate.clear()
                analyzer.recalibrate_posture()
            if self._relearn.is_set():
                self._relearn.clear()
                engine.reset_baseline()
            analyzer.set_cosmetics(self._cosmetics)
            lighting = lighting_guard.process(frame, timestamp)
            appearance = analyzer.process(frame, observation, lighting, timestamp)
            if self._checkin.is_set():
                checkin = checkin or CheckInCapture(self._config.checkin)
                state = checkin.process(frame, observation, lighting, timestamp)
                if state.photo is not None:
                    self._checkin.clear()
                self.checkin_ready.emit(self._mirrored(frame), state)
            else:
                checkin = None
            if timestamp >= next_update:
                next_update = timestamp + self._config.dsp.update_interval_s
                self.appearance_ready.emit(appearance)
                self.snapshot_ready.emit(engine.process(timestamp))
            if self._emit_frames:
                self.frame_ready.emit(self._debug_frame(frame, observation, appearance))
        if recorder is not None:
            self.recording_done.emit(False)

    def _record_signal(
        self,
        recorder: SignalRecorder,
        tracker: FaceTracker,
        frame: cv2.typing.MatLike,
        observation: FaceObservation,
        timestamp: float,
    ) -> Optional[SignalRecorder]:
        """Add one frame; None once the recording has ended."""
        pose = observation.pose
        try:
            done = recorder.add(
                timestamp,
                observation.motion_corrupted,
                (observation.ipd_px, pose.yaw, pose.pitch),
                tracker.region_colors(frame, observation),
                self._screen_light.latest(),
            )
        except OSError:
            log.exception("Could not save the signal recording")
            self.recording_done.emit(False)
            return None
        if done:
            self.recording_done.emit(True)
        return None if done else recorder

    @staticmethod
    def _mirrored(frame: cv2.typing.MatLike) -> QImage:
        mirror = cv2.flip(frame, 1)
        height, width = mirror.shape[:2]
        return QImage(
            mirror.data, width, height, mirror.strides[0], QImage.Format.Format_BGR888
        ).copy()

    @staticmethod
    def _debug_frame(
        frame: cv2.typing.MatLike, observation: FaceObservation, appearance: AppearanceSnapshot
    ) -> DebugFrame:
        canvas = draw_overlay(frame, observation, appearance)
        height, width = canvas.shape[:2]
        # copy() detaches the image from the NumPy buffer before it changes thread.
        image = QImage(
            canvas.data, width, height, canvas.strides[0], QImage.Format.Format_BGR888
        ).copy()
        return DebugFrame(
            image=image,
            face_found=observation.face_found,
            motion_corrupted=observation.motion_corrupted,
            motion=observation.motion,
            skin_pixels=observation.skin_pixels,
        )


def signal_path(config: AppConfig) -> Path:
    return config.storage.db_path.expanduser().parent / "signal.csv"


class ContextWorker(QThread):
    """Polls the frontmost window; its subprocess calls may block briefly."""

    context_ready = pyqtSignal(object)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        watcher = WindowWatcher(self._config.context)
        while not self._stop_event.is_set():
            self.context_ready.emit(watcher.poll())
            self._stop_event.wait(self._config.context.poll_interval_s)


def _tray_icon() -> QIcon:
    """Pulse glyph; macOS recolours it for light and dark menu bars."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    color = QColor("black") if sys.platform == "darwin" else QColor("#3DFFA2")
    pen = QPen(color, 6)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    trace = ((4, 34), (18, 34), (26, 12), (38, 54), (46, 34), (60, 34))
    painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in trace]))
    painter.end()
    icon = QIcon(pixmap)
    icon.setIsMask(sys.platform == "darwin")
    return icon


class BioHudController(QObject):
    """Wires workers, interventions and windows together on the GUI thread."""

    # Emitted from the commander's thread; Qt queues it onto the GUI thread.
    directive_ready = pyqtSignal(object)
    # Emitted from the care service's thread after it changed the database.
    care_updated = pyqtSignal()
    # Emitted from the voice thread.
    speech_finished = pyqtSignal()

    def __init__(self, app: QApplication, config: AppConfig, debug: bool, dashboard: bool) -> None:
        super().__init__()
        self._app = app
        self._config = config
        self._snapshot = BiometricSnapshot(timestamp=0.0)
        self._context = WindowContext()
        self._appearance = AppearanceSnapshot()
        self._next_record = time.perf_counter() + config.storage.snapshot_interval_s
        self._open_dashboard = dashboard
        self._camera_ok = True
        self._last_request = float("-inf")
        self._requested_for: Optional[tuple[Status, bool, str]] = None
        self._warned_about: tuple[bool, ...] = ()
        self._request_id = 0
        self._was_muted = False
        # A relearn is pending until the worker reports a baseline-free snapshot.
        self._awaiting_reset = False
        self._break_due = False
        self._breaks = BreakMonitor(config.breaks)
        self._camera_paused = False
        self._settings_path = config.storage.db_path.expanduser().parent / "settings.json"
        self._settings = UserSettings.load(self._settings_path)
        self._camera_key = str(config.vision.camera_index)
        self._is_shut_down = False
        sharing = self._settings.sharing_for(config.ai.base_url)

        self._hud = HudOverlay(config.theme, config.dsp.min_confidence)
        if self._settings.hud_position is not None:
            self._hud.place(QPoint(*self._settings.hud_position))
        self._hud.placed.connect(self._on_hud_placed)
        self._debug: Optional[DebugWindow] = None
        if debug:
            self._debug = DebugWindow(config.theme)
            self._debug.closed.connect(app.quit)

        self._ducker = AudioDucker(config.interventions)
        self._interventions = InterventionManager(
            config.interventions,
            self._ducker,
            self._on_overload,
            audio_enabled=self._settings.lower_volume,
        )
        self._database = LongitudinalDatabase(config.storage)
        self._database.set_retention(self._settings.retention_days)
        self._care = CareService(
            self._database,
            CareAdvisor(config.care, config.appearance),
            config.ai,
            sharing,
            self._settings.experimental,
            self.care_updated.emit,
        )
        self._photos = CheckInStore(config.storage.db_path.parent / "checkins")
        self._dashboard = DiagnosticsDashboard(self._database, config, self._settings, self._photos)
        self._checkin_window = CheckInWindow()
        self._checkin_window.closed.connect(lambda: self._biometrics.set_checkin(False))
        self._checkin_window.skipped.connect(self._skip_checkin)
        self._dashboard.compare_page.photo_requested.connect(self._start_checkin)
        self._dashboard.settings_page.voice_sample_requested.connect(self._play_voice_sample)

        self._screen_light = ScreenLight()
        self._next_screen_start = 0.0
        self._typing = TypingRhythm(config.typing)
        self._flow = FlowMonitor(config.flow)
        self._fatigue = FatigueMonitor(config.fatigue, self._settings.typing_samples)
        self._fatigue_alert: Optional[FatigueAlert] = None
        self._voice = Voice(config.voice, config.theme.tactical, self.speech_finished.emit)
        self.speech_finished.connect(self._on_speech_finished)
        self._spoken_at: dict[str, float] = {}
        self._bad_posture_since: Optional[float] = None
        self._focus_sound = FocusSound(
            config.storage.db_path.expanduser().parent, config.voice.focus_sound_volume
        )
        self._sound_wanted = False
        self._signal_log: Counter[str] = Counter()
        self.care_updated.connect(self._dashboard.refresh)
        self._guide = GuideWindow()
        self._guide.closed.connect(self._on_guide_closed)
        self._breathing = BreathingWindow()
        overview = self._dashboard.overview
        overview.breathing_requested.connect(self._breathing.present)
        overview.recalibration_requested.connect(self._recalibrate_posture)
        overview.baseline_requested.connect(self._relearn_baseline)
        self._dashboard.settings_page.changed.connect(self._apply_settings)
        self._dashboard.history_deleted.connect(self._forget_everything)
        overview.guide_requested.connect(self._guide.present)
        overview.recording_requested.connect(self._start_recording)
        self._recording_since: Optional[float] = None
        self._record_when_ready = False
        self._hud_wanted = True
        app.focusWindowChanged.connect(lambda _window: self._place_hud())
        self._tray_menu = QMenu()
        self._tray = self._build_tray()

        self._commander = TacticalCommander(config.ai, sharing, self.directive_ready.emit)
        self._biometrics = BiometricWorker(
            config,
            emit_frames=debug,
            posture_reference_ipd=self._settings.posture_ipd.get(self._camera_key),
            baseline=(
                Baseline(self._settings.baseline_bpm, self._settings.baseline_rmssd)
                if self._settings.baseline_bpm is not None
                else None
            ),
            cosmetics=self._settings.experimental,
            screen_light=self._screen_light,
        )
        self._biometrics.checkin_ready.connect(self._on_checkin)
        self._biometrics.recording_done.connect(self._on_recording_done)
        self._dashboard.settings_page.recording_requested.connect(self._start_recording)
        # Runs even when no readings arrive, so a lowered volume always comes back.
        self._safety_timer = QTimer(self)
        self._safety_timer.setInterval(1000)
        self._safety_timer.timeout.connect(self._on_safety_tick)
        self._context_worker = ContextWorker(config)

        self.directive_ready.connect(self._on_directive)
        self._biometrics.snapshot_ready.connect(self._on_worker_snapshot)
        self._biometrics.appearance_ready.connect(self._on_worker_appearance)
        self._biometrics.camera_state.connect(self._on_camera_state)
        self._context_worker.context_ready.connect(self._on_context)
        if self._debug is not None:
            self._biometrics.frame_ready.connect(self._debug.set_frame)
        app.aboutToQuit.connect(self.shutdown)

    def ask_consent(self) -> None:
        """Before the camera opens: what may the AI provider receive?"""
        ai = self._config.ai
        if not ai.api_key or self._settings.ai_provider == ai.base_url:
            return
        sharing = ConsentDialog(ai).answer()
        if sharing is None:
            return
        self._settings.ai_provider = ai.base_url
        self._settings.ai_sharing = sharing
        # The settings tab was built before the answer.
        self._dashboard.settings_page.show_sharing(sharing)
        self._apply_settings()

    def start(self) -> None:
        self._ducker.start()
        self._voice.start()
        self._apply_features()
        self._commander.start()
        self._care.start()
        self._context_worker.start()
        self._biometrics.start()
        self._safety_timer.start()
        self._hud.show()
        if self._debug is not None:
            self._debug.show()
        self._tray.show()
        if self._open_dashboard:
            self._dashboard.present()
        if not self._settings.guide_seen:
            self._guide.present()

    def _build_tray(self) -> QSystemTrayIcon:
        entries = (
            ("Özet ve ayarlar", self._dashboard.present),
            ("Nefes molası (2 dk)", self._breathing.present),
            ("Odak sesini çal", self._toggle_focus_sound),
            ("Akış modundan çık", self._leave_flow),
            None,
            ("Kamerayı duraklat", self._toggle_camera),
            ("Uyarıları 1 saat sustur", self._toggle_mute),
            ("Nabzım çok yükselince sesi kıs", self._toggle_lower_volume),
            ("Sesi şimdi geri aç", self._interventions.release),
            ("Göstergeyi gizle", self._toggle_hud),
            None,
            ("Sakin nabzımı yeniden ölç", self._relearn_baseline),
            ("Duruşumu yeniden ayarla", self._recalibrate_posture),
            None,
            ("Nasıl kullanılır?", self._guide.present),
            ("Çık", self._app.quit),
        )
        for entry in entries:
            if entry is None:
                self._tray_menu.addSeparator()
                continue
            label, action = entry
            item = self._tray_menu.addAction(label)
            item.triggered.connect(lambda _=False, run=action: run())
            if action == self._toggle_camera:
                self._camera_item = item
            elif action == self._toggle_hud:
                self._hud_item = item
            elif action == self._toggle_focus_sound:
                self._sound_item = item
                item.setCheckable(True)
            elif action == self._leave_flow:
                self._flow_item = item
                item.setVisible(False)
            elif action == self._toggle_mute:
                self._mute_item = item
            elif action == self._toggle_lower_volume:
                self._volume_item = item
                item.setCheckable(True)
                item.setChecked(self._settings.lower_volume)
            elif action == self._interventions.release:
                self._restore_item = item
                item.setVisible(False)
        tray = QSystemTrayIcon(_tray_icon(), self)
        tray.setToolTip("BIO-HUD")
        tray.setContextMenu(self._tray_menu)
        return tray

    def _toggle_hud(self) -> None:
        self._hud_wanted = not self._hud_wanted
        self._hud_item.setText("Göstergeyi gizle" if self._hud_wanted else "Göstergeyi göster")
        self._place_hud()

    def _on_hud_placed(self, position: Optional[QPoint]) -> None:
        self._settings.hud_position = None if position is None else [position.x(), position.y()]
        self._settings.save(self._settings_path)

    def _place_hud(self) -> None:
        """In its default corner, step aside for the summary window underneath it."""
        window = self._dashboard
        covers = (
            not self._hud.moved_by_user
            and window.isVisible()
            and window.isActiveWindow()
            and window.frameGeometry().intersects(self._hud.geometry())
        )
        visible = self._hud_wanted and not covers
        if visible != self._hud.isVisible():
            self._hud.setVisible(visible)

    def _toggle_mute(self) -> None:
        if self._interventions.muted:
            self._interventions.unmute()
        else:
            self._interventions.mute(self._config.interventions.mute_s)
        self._on_safety_tick()

    def _toggle_lower_volume(self) -> None:
        self._settings.lower_volume = not self._settings.lower_volume
        self._dashboard.settings_page.show_lower_volume(self._settings.lower_volume)
        self._apply_settings()

    def _apply_settings(self) -> None:
        """Save the settings and hand them to everything that uses them."""
        settings = self._settings
        settings.save(self._settings_path)
        sharing = settings.sharing_for(self._config.ai.base_url)
        self._commander.set_sharing(sharing)
        self._care.configure(sharing, settings.experimental)
        self._biometrics.set_cosmetics(settings.experimental)
        self._interventions.set_audio_enabled(settings.lower_volume)
        self._interventions.set_blocked(settings.excludes(self._context.app))
        self._volume_item.setChecked(settings.lower_volume)
        try:
            self._database.set_retention(settings.retention_days)
            self._photos.prune(settings.retention_days)
        except (OSError, sqlite3.Error):
            log.exception("Could not apply the retention period")
        self._apply_features()
        self._dashboard.apply_settings()

    # Optional features ------------------------------------------------------

    def _apply_features(self) -> None:
        settings, page = self._settings, self._dashboard.settings_page
        self._ducker.set_level(
            self._config.voice.duck_volume
            if settings.voice
            else self._config.interventions.duck_volume
        )
        if settings.typing:
            self._typing.start()
        else:
            self._typing.stop()
            self._flow.reset()
            self._fatigue_alert = None
        if settings.screen_light and not has_permission():
            request_permission()
        self._next_screen_start = 0.0
        self._keep_screen_light()
        missing = settings.voice and self._voice.find() is None
        page.show_note(
            "voice",
            "Türkçe ses bulunamadı. Sistem Ayarları > Erişilebilirlik > Seslendirilen İçerik "
            "bölümünden Türkçe bir ses indir."
            if missing
            else "",
        )
        page.show_note(
            "typing",
            "Yazım ritmi yalnızca Mac'te çalışıyor."
            if settings.typing and not self._typing.supported()
            else "",
        )
        self._update_focus()

    def _keep_screen_light(self) -> None:
        """Start, stop or revive the screen reader; it ends when the display sleeps."""
        if not self._settings.screen_light or self._camera_paused:
            self._screen_light.stop()
        elif not self._screen_light.running and time.monotonic() >= self._next_screen_start:
            self._next_screen_start = time.monotonic() + 30.0
            self._screen_light.start()
        waiting = self._settings.screen_light and not self._screen_light.running
        self._dashboard.settings_page.show_note(
            "screen_light",
            "Henüz çalışmıyor. Sistem Ayarları > Gizlilik ve Güvenlik > Ekran Kaydı'nda BIO-HUD'a "
            "izin ver, sonra uygulamayı kapatıp aç."
            if waiting and not self._camera_paused
            else "",
        )

    def _update_focus(self) -> None:
        """Once a second: flow, fatigue, focus sound and the overview card."""
        now = time.monotonic()
        enabled = self._settings.typing
        typing = self._typing.summary() if enabled else TypingSummary()
        was_flowing = self._flow.active
        if enabled and not self._camera_paused:
            self._flow.update(
                self._context.app, self._context.category, self._snapshot.status, typing, now
            )
            self._fatigue_alert = self._fatigue.update(typing, self._snapshot, now)
            if self._fatigue_alert is not None:
                # The rhythm is no longer fluent, and this warning must be seen.
                self._flow.reset()
            if self._fatigue.samples != self._settings.typing_samples:
                self._settings.typing_samples = self._fatigue.samples
                self._settings.save(self._settings_path)
        else:
            self._flow.reset()
        flowing = self._flow.active
        if flowing != was_flowing:
            log.info("Flow %s", "started" if flowing else "ended")
            self._requested_for = None
        self._hud.set_flow(flowing)
        self._flow_item.setVisible(flowing)
        self._focus_sound.set_playing(
            self._sound_wanted or (self._settings.focus_sound and flowing)
        )
        self._sound_item.setChecked(self._focus_sound.playing)
        self._dashboard.overview.set_focus(
            plain_text.focus_insight(
                enabled,
                flowing,
                self._flow.focused_s(now),
                typing,
                self._fatigue.baseline is not None,
                self._fatigue_alert,
            )
        )
        if self._fatigue_alert is not None:
            self._speak("fatigue", plain_text.spoken_fatigue(self._fatigue_alert))

    def _leave_flow(self) -> None:
        self._flow.reset()
        self._hud.set_flow(False)
        self._requested_for = None
        self._update_focus()

    def _toggle_focus_sound(self) -> None:
        # Switching off also overrides the automatic sound of the current flow.
        playing = self._focus_sound.playing
        self._sound_wanted = not playing
        if playing and self._flow.active and self._settings.focus_sound:
            self._settings.focus_sound = False
            self._settings.save(self._settings_path)
            self._dashboard.settings_page.show_feature("focus_sound", False)
        self._update_focus()

    def _on_overload(self) -> None:
        self._hud.trigger_alert()
        self._speak("overload", plain_text.spoken_overload(self._snapshot, self._appearance))

    def _speak(self, kind: str, text: str) -> None:
        """Say one sentence unless the user wants quiet or heard this kind recently."""
        config, now = self._config.voice, time.monotonic()
        quiet = self._is_quiet() or self._interventions.blocked or self._camera_paused
        recent = now - self._spoken_at.get(kind, float("-inf")) < config.cooldown_s
        if not self._settings.voice or quiet or recent or self._voice.find() is None:
            return
        self._spoken_at[kind] = now
        delay = 0.0
        if self._settings.lower_volume:
            self._ducker.duck()
            delay = config.duck_lead_s
        self._voice.say(text, delay)

    def _play_voice_sample(self) -> None:
        self._voice.say(plain_text.spoken_posture("SLOUCH"))

    def _on_speech_finished(self) -> None:
        if not self._interventions.active:
            self._ducker.restore()

    def _watch_posture(self, now: float) -> None:
        if not self._appearance.posture_alert:
            self._bad_posture_since = None
            return
        if self._bad_posture_since is None:
            # The alert itself already waited this long.
            self._bad_posture_since = now - self._config.appearance.posture_alert_s
        if now - self._bad_posture_since >= self._config.voice.posture_after_s:
            self._speak("posture", plain_text.spoken_posture(self._appearance.posture_issue))

    # Daily photo -------------------------------------------------------------

    def record_when_ready(self) -> None:
        """Start the signal recording once the camera sees a face."""
        self._record_when_ready = True

    def _start_recording(self) -> None:
        if self._recording_since is not None:
            return
        if self._camera_paused or not self._camera_ok:
            self._show_recording("Önce kamerayı aç")
            return
        self._biometrics.start_recording()
        self._recording_since = time.monotonic()
        self._show_recording_progress()

    def _show_recording(self, text: str) -> None:
        self._dashboard.settings_page.show_recording(text)
        self._dashboard.overview.show_recording(text)

    def _show_recording_progress(self) -> None:
        if self._recording_since is not None:
            left = max(60.0 - (time.monotonic() - self._recording_since), 0.0)
            self._show_recording(f"Kaydediliyor, {left:.0f} sn")

    def _on_recording_done(self, saved: bool) -> None:
        self._recording_since = None
        self._show_recording("Kayıt tamam" if saved else "Yarıda kaldı, yeniden dene")

    def _offer_checkin(self) -> None:
        today = date.today()
        if (
            self._settings.checkin
            and self._settings.checkin_skipped != today.isoformat()
            and self._appearance.face_found
            and not self._is_quiet()
            and not self._interventions.blocked
            and not self._checkin_window.isVisible()
            and not self._guide.isVisible()
            and not self._photos.path(today).exists()
        ):
            self._start_checkin()

    def _start_checkin(self) -> None:
        self._checkin_window.present()
        if self._camera_paused:
            self._checkin_window.finish("Önce menüden kamerayı yeniden aç.")
            return
        self._biometrics.set_checkin(True)

    def _skip_checkin(self) -> None:
        self._settings.checkin_skipped = date.today().isoformat()
        self._settings.save(self._settings_path)

    def _on_checkin(self, image: QImage, state: CheckInState) -> None:
        if not self._checkin_window.isVisible():
            return
        self._checkin_window.update_state(image, state)
        if state.photo is None:
            return
        try:
            self._photos.save(date.today(), state.photo)
        except OSError:
            log.exception("Could not save the photo")
            self._skip_checkin()
            self._checkin_window.finish("Fotoğraf kaydedilemedi.")
            return
        self._checkin_window.finish("Kaydedildi. Yarın görüşürüz.")
        self._dashboard.compare_page.refresh()
        self._dashboard.apply_settings()

    def _on_safety_tick(self) -> None:
        self._interventions.tick()
        self._hud.set_intervening(self._interventions.active)
        self._restore_item.setVisible(self._interventions.active)
        self._place_hud()
        if self._record_when_ready and self._camera_ok and self._appearance.face_found:
            self._record_when_ready = False
            self._start_recording()
        self._show_recording_progress()
        self._update_focus()
        self._watch_posture(time.monotonic())
        self._offer_checkin()
        self._keep_screen_light()
        muted = self._interventions.muted
        if muted == self._was_muted:
            return
        self._was_muted = muted
        self._requested_for = None
        self._mute_item.setText("Uyarıları yeniden aç" if muted else "Uyarıları 1 saat sustur")
        if muted and not self._camera_paused:
            until = time.time() + self._config.interventions.mute_s
            clock = time.strftime("%H:%M", time.localtime(until))
            self._hud.set_directive(
                self._wording(
                    f"Uyarılar {clock} saatine kadar susturuldu.", f"Alerts muted until {clock}."
                ),
                False,
            )

    def _forget_everything(self) -> None:
        signal_path(self._config).unlink(missing_ok=True)
        self._settings.typing_samples = []
        self._fatigue = FatigueMonitor(self._config.fatigue, [])
        self._relearn_baseline()

    def _relearn_baseline(self) -> None:
        self._settings.baseline_bpm = None
        self._settings.baseline_rmssd = None
        self._settings.baseline_date = ""
        self._settings.save(self._settings_path)
        self._awaiting_reset = True
        self._biometrics.relearn_baseline()

    def _store_baseline(self, snapshot: BiometricSnapshot) -> None:
        if self._awaiting_reset:
            # Snapshots queued before the reset still carry the old baseline.
            self._awaiting_reset = snapshot.bpm is None or snapshot.baseline_bpm is not None
            return
        settings = self._settings
        learned = (snapshot.baseline_bpm, snapshot.baseline_rmssd)
        if snapshot.baseline_bpm is None or learned == (
            settings.baseline_bpm,
            settings.baseline_rmssd,
        ):
            return
        settings.baseline_bpm, settings.baseline_rmssd = learned
        settings.baseline_date = date.today().isoformat()
        settings.save(self._settings_path)

    def _toggle_camera(self) -> None:
        self._camera_paused = not self._camera_paused
        self._biometrics.set_paused(self._camera_paused)
        self._hud.set_camera_paused(self._camera_paused)
        self._camera_item.setText(
            "Kamerayı yeniden aç" if self._camera_paused else "Kamerayı duraklat"
        )
        self._requested_for = None
        if self._camera_paused:
            self._interventions.release()
            self._screen_light.stop()
            self._clear_readings()
            self._hud.set_directive(
                self._wording(
                    "Kamera duraklatıldı. Menüden yeniden açabilirsin.",
                    "Camera paused. Resume from the menu.",
                ),
                False,
            )

    def _wording(self, plain: str, tactical: str) -> str:
        return tactical if self._config.theme.tactical else plain

    def _clear_readings(self) -> None:
        now = time.perf_counter()
        self._on_appearance(AppearanceSnapshot(timestamp=now))
        self._on_snapshot(BiometricSnapshot(timestamp=now))

    def _recalibrate_posture(self) -> None:
        self._settings.posture_ipd.pop(self._camera_key, None)
        self._settings.save(self._settings_path)
        self._biometrics.recalibrate_posture()

    def _on_guide_closed(self) -> None:
        if not self._settings.guide_seen:
            self._settings.guide_seen = True
            self._settings.save(self._settings_path)

    def shutdown(self) -> None:
        if self._is_shut_down:
            return
        self._is_shut_down = True
        self._safety_timer.stop()
        self._biometrics.stop()
        self._context_worker.stop()
        self._screen_light.stop()
        self._typing.stop()
        self._voice.stop()
        self._focus_sound.stop()
        self._commander.stop()
        # Camera first: its indicator light should go out immediately.
        for worker, timeout_ms in ((self._biometrics, 4000), (self._context_worker, 5000)):
            if worker.isRunning() and not worker.wait(timeout_ms):
                log.warning("%s did not stop in time; terminating", type(worker).__name__)
                worker.terminate()
                worker.wait(1000)
        self._ducker.stop()
        self._care.stop()
        self._database.close()
        self._tray.hide()

    def _on_worker_snapshot(self, snapshot: BiometricSnapshot) -> None:
        # Updates queued before a pause must not bring old readings back.
        if not self._camera_paused:
            self._on_snapshot(snapshot)
            self._store_baseline(snapshot)
            self._log_signal(snapshot)

    def _log_signal(self, snapshot: BiometricSnapshot) -> None:
        """Once a minute, write down what kept the pulse from being read."""
        missing = snapshot.status is Status.NO_TARGET
        self._signal_log["no_face" if missing else snapshot.rejection or "read"] += 1
        total = self._signal_log.total()
        if total * self._config.dsp.update_interval_s < 60.0:
            return
        shares = ", ".join(
            f"{name} {100 * count / total:.0f}%" for name, count in self._signal_log.most_common()
        )
        log.info("Signal: %s; %.0f fps", shares, snapshot.camera_fps)
        self._signal_log.clear()

    def _on_worker_appearance(self, appearance: AppearanceSnapshot) -> None:
        if self._camera_paused:
            return
        self._on_appearance(appearance)
        reference = appearance.posture_reference_ipd
        if reference is not None and self._camera_key not in self._settings.posture_ipd:
            self._settings.posture_ipd[self._camera_key] = round(reference, 2)
            self._settings.save(self._settings_path)

    def _on_snapshot(self, snapshot: BiometricSnapshot) -> None:
        self._snapshot = snapshot
        if snapshot.status is Status.OVERLOAD and self._flow.active:
            # The one thing that may interrupt flow must do so at once.
            self._update_focus()
        self._interventions.update(snapshot.status)
        self._hud.set_intervening(self._interventions.active)
        self._hud.set_snapshot(snapshot)
        self._dashboard.set_vitals(snapshot)
        self._breathing.set_bpm(snapshot)
        self._guide.update_state(snapshot, self._appearance)
        if self._debug is not None:
            self._debug.set_snapshot(snapshot)
        self._request_directive()

    def _on_appearance(self, appearance: AppearanceSnapshot) -> None:
        self._appearance = appearance
        self._break_due = self._breaks.update(appearance.face_found, time.monotonic())
        self._hud.set_appearance(appearance)
        self._dashboard.set_live(appearance)
        if self._debug is not None:
            self._debug.set_appearance(appearance)
        self._record_if_due()

    def _record_if_due(self) -> None:
        """Every minute; a due reading waits until the light is stable."""
        now = time.perf_counter()
        appearance, vitals = self._appearance, self._snapshot
        if now < self._next_record or not (appearance.lighting_stable and appearance.face_found):
            return
        self._next_record = now + self._config.storage.snapshot_interval_s
        self._care.record(
            SessionSnapshot(
                timestamp=time.time(),
                bpm=vitals.bpm,
                rmssd=vitals.rmssd,
                stress=vitals.stress,
                perclos=appearance.perclos,
                undereye_darkness=appearance.undereye_darkness,
                undereye_puffiness=appearance.undereye_puffiness,
                skin_redness=appearance.skin_redness,
                skin_texture=appearance.skin_texture,
                hairline_ratio=appearance.hairline_ratio,
                hair_density=appearance.hair_density,
                posture_score=appearance.posture_score,
                blink_rate=appearance.blink_rate,
            )
        )

    def _on_context(self, context: WindowContext) -> None:
        self._context = context
        self._interventions.set_blocked(self._settings.excludes(context.app))
        self._hud.set_context(context)

    def _on_camera_state(self, connected: bool) -> None:
        self._camera_ok = connected
        self._requested_for = None
        if not connected:
            log.warning("Camera unavailable; check its index and permission. Retrying.")
            self._clear_readings()
            self._hud.set_directive(
                self._wording(
                    "Kamera açılamadı. Kamera iznini kontrol et.",
                    "Camera offline. Check permission and index.",
                ),
                False,
            )

    def _on_directive(self, directive: Directive) -> None:
        """Show a reply only if it answers the newest request and nothing changed since."""
        usable = self._camera_ok and not self._camera_paused and not self._is_quiet()
        current = (
            directive.request_id == self._request_id
            and self._requested_for == self._situation()
            and self._warned_about == self._warnings()
        )
        if usable and current:
            self._hud.set_directive(directive.text, directive.from_llm)

    def _situation(self) -> tuple[Status, bool, str]:
        return (self._snapshot.status, self._snapshot.bpm is not None, self._context.app)

    def _is_quiet(self) -> bool:
        return self._interventions.muted or self._flow.active

    def _warnings(self) -> tuple[bool, ...]:
        return (
            self._appearance.posture_alert,
            self._appearance.eye_fatigue_high,
            self._appearance.low_blink,
            self._break_due,
            self._fatigue_alert is not None,
        )

    def _request_directive(self) -> None:
        """Ask on a status change at once, on an app change or refresh rate-limited."""
        if not self._camera_ok or self._camera_paused or self._is_quiet():
            return
        now = time.monotonic()
        waited = now - self._last_request
        situation = self._situation()
        previous = self._requested_for
        status_changed = previous is None or previous[:2] != situation[:2]
        warnings = self._warnings()
        # Cleared warnings matter too: their directive must leave the HUD.
        warnings_changed = warnings != self._warned_about
        app_changed = previous != situation and waited >= self._config.ai.min_interval_s
        refresh = waited >= self._config.ai.refresh_interval_s
        if not (status_changed or warnings_changed or app_changed or refresh):
            return
        self._warned_about = warnings
        self._last_request = now
        self._requested_for = situation
        self._request_id += 1
        self._commander.request(
            Telemetry(
                status=self._snapshot.status,
                bpm=self._snapshot.bpm,
                rmssd=self._snapshot.rmssd,
                stress_score=self._snapshot.stress,
                active_app=self._context.app,
                window_title=self._context.title,
                switch_rate=self._context.switch_rate,
                category=self._context.category,
                posture_alert=self._appearance.posture_alert,
                eye_fatigue_high=self._appearance.eye_fatigue_high,
                low_blink=self._appearance.low_blink,
                break_due=self._break_due,
                fatigue=(
                    plain_text.fatigue_text(self._fatigue_alert, self._config.theme.tactical)
                    if self._fatigue_alert is not None
                    else ""
                ),
                request_id=self._request_id,
            )
        )


def _objc_send(
    receiver: int, selector: bytes, *arguments: tuple[type, object], result: type = ctypes.c_void_p
) -> int:
    """Send one Objective-C message; `arguments` are (ctypes type, value) pairs."""
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    types = [kind for kind, _ in arguments]
    prototype = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *types)
    send = prototype(("objc_msgSend", objc))
    return send(receiver, objc.sel_registerName(selector), *(value for _, value in arguments))


def _objc_class(name: bytes) -> int:
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    return objc.objc_getClass(name)


def _become_accessory_app() -> None:
    """macOS: no Dock icon and no activation, so the HUD never takes focus."""
    shared = _objc_send(_objc_class(b"NSApplication"), b"sharedApplication")
    accessory_policy = 1  # NSApplicationActivationPolicyAccessory
    _objc_send(
        shared, b"setActivationPolicy:", (ctypes.c_long, accessory_policy), result=ctypes.c_bool
    )


def _camera_authorization() -> int:
    """AVAuthorizationStatus: 0 not asked yet, 1 restricted, 2 denied, 3 authorized."""
    ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
    video = _objc_send(
        _objc_class(b"NSString"), b"stringWithUTF8String:", (ctypes.c_char_p, b"vide")
    )
    return _objc_send(
        _objc_class(b"AVCaptureDevice"),
        b"authorizationStatusForMediaType:",
        (ctypes.c_void_p, video),
        result=ctypes.c_long,
    )


def _request_camera_access(camera_index: int) -> None:
    """macOS: show the permission dialog, which OpenCV can do on the main thread only.

    The answer may come later; the worker keeps retrying until the camera opens.
    """
    status = _camera_authorization()
    if status == 0:
        log.info("Requesting camera permission")
        cv2.VideoCapture(camera_index).release()
    elif status in (1, 2):
        log.error(
            "Camera access is denied. Allow it for the app that started BIO-HUD in System "
            "Settings > Privacy & Security > Camera, then restart that app."
        )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bio-hud", description="Closed-loop biometric autopilot")
    parser.add_argument("--debug", action="store_true", help="open the diagnostics window")
    parser.add_argument(
        "--dashboard", action="store_true", help="open the diagnostics and prescriptions window"
    )
    parser.add_argument(
        "--tactical", action="store_true", help="English RoboCop HUD instead of plain Turkish"
    )
    parser.add_argument(
        "--record", action="store_true", help="record one minute of signal numbers at the start"
    )
    parser.add_argument("--cam", type=int, default=0, metavar="INDEX", help="camera index")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = AppConfig()
    config = replace(
        config,
        vision=replace(config.vision, camera_index=args.cam),
        ai=replace(config.ai, tactical=args.tactical),
        theme=replace(config.theme, tactical=args.tactical),
    )

    hud_only_on_mac = sys.platform == "darwin" and not args.debug
    if hud_only_on_mac:
        # Stops Qt from turning the process into a regular foreground application.
        os.environ["QT_MAC_DISABLE_FOREGROUND_APPLICATION_TRANSFORM"] = "1"
    app = QApplication(sys.argv[:1])
    if hud_only_on_mac and app.platformName() == "cocoa":
        _become_accessory_app()
    app.setApplicationName("BIO-HUD")
    app.setQuitOnLastWindowClosed(False)
    controller = BioHudController(app, config, args.debug, args.dashboard)
    if args.record:
        controller.record_when_ready()

    for name in ("SIGINT", "SIGTERM"):
        signal.signal(getattr(signal, name), lambda *_: app.quit())
    # Qt's event loop runs in C++; this gives Python regular chances to see signals.
    heartbeat = QTimer()
    heartbeat.timeout.connect(lambda: None)
    heartbeat.start(150)

    controller.ask_consent()
    if sys.platform == "darwin":
        _request_camera_access(args.cam)
    controller.start()
    try:
        return app.exec()
    finally:
        controller.shutdown()


if __name__ == "__main__":
    sys.exit(main())
