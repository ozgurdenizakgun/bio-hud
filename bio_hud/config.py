"""Application configuration and the status vocabulary shared by all modules."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Status(str, Enum):
    NO_TARGET = "NO_TARGET"
    CALIBRATING = "CALIBRATING"
    OPTIMAL = "OPTIMAL"
    ELEVATED = "ELEVATED"
    OVERLOAD = "OVERLOAD"


@dataclass(frozen=True)
class VisionConfig:
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    requested_fps: int = 30
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    # Nose-tip travel in inter-ocular distances, normalised to a 1/30 s frame step.
    motion_threshold: float = 0.035
    # Frames stay flagged this long after a jerk, while exposure and mesh settle.
    motion_settle_s: float = 0.15
    # Pixels outside this range are shadow or specular/clipped and carry no pulse.
    min_pixel_level: int = 25
    max_pixel_level: int = 250
    min_skin_pixels: int = 400
    camera_retry_s: float = 2.0
    # Past the first angle the far cheek turns away from the camera and is left out
    # of the pulse signal; it returns below the second.
    far_cheek_drop_yaw_deg: float = 20.0
    far_cheek_return_yaw_deg: float = 14.0


@dataclass(frozen=True)
class DspConfig:
    window_s: float = 12.0
    warmup_s: float = 4.5
    resample_hz: float = 30.0
    min_camera_fps: float = 8.0
    band_hz: tuple[float, float] = (0.75, 3.0)
    filter_order: int = 4
    pos_window_s: float = 1.6
    # Gaps up to this long are interpolated; longer ones restart the window.
    max_gap_s: float = 1.0
    min_valid_fraction: float = 0.5
    refractory_s: float = 0.35
    peak_prominence: float = 0.45
    edge_guard_s: float = 0.25
    welch_segment_s: float = 8.0
    welch_nfft: int = 4096
    agreement_tolerance: float = 0.12
    ectopic_tolerance: float = 0.25
    min_ibi_diffs: int = 4
    # Beats are timed on a band this wide around the pulse rate (fractions of it).
    # Narrower rejects more noise but starts to erase real variability.
    beat_band: tuple[float, float] = (0.6, 1.6)
    # Confidence is the share of in-band power around the pulse peak. Pure noise
    # reaches 0.6 in ~1.5 % of windows, hence the stricter bar when the spectral
    # and beat-interval estimates disagree.
    min_confidence: float = 0.60
    min_confidence_unconfirmed: float = 0.75
    # Timing jitter inflates RMSSD long before it harms BPM; below this, no HRV.
    min_confidence_hrv: float = 0.88
    # A new rate must repeat for this long, within the tolerance, before it is shown.
    # One lucky window of a noisy picture is not a pulse.
    confirm_s: float = 3.0
    confirm_tolerance_bpm: float = 8.0
    # Evidence for a weak pulse is added up over time (see dsp/pulse_tracker.py).
    track_segment_s: float = 8.0
    track_drift_bpm: float = 1.5
    track_tolerance_bpm: float = 6.0
    track_forget: float = 0.02
    track_trust: float = 0.5
    track_min_probability: float = 0.9
    update_interval_s: float = 0.2
    smoothing_tau_s: float = 4.0
    hold_s: float = 10.0
    # An older reading stays visible this long, marked with its age.
    remember_s: float = 900.0
    face_lost_s: float = 1.5


@dataclass(frozen=True)
class StressConfig:
    # Accepted signal needed before a personal baseline exists. HRV has its own
    # amount, because it is only available while the signal is very clean.
    # Real webcams deliver clean signal only part of the time, so this takes longer
    # on the clock.
    baseline_s: float = 15.0
    baseline_hrv_s: float = 30.0
    # HRV may arrive after the BPM baseline, but then counts only near that pulse.
    calm_margin_bpm: float = 8.0
    baseline_bpm_range: tuple[float, float] = (50.0, 90.0)
    baseline_rmssd_range: tuple[float, float] = (20.0, 90.0)
    # BPM above baseline, and fraction of RMSSD lost, that count as 100 %.
    bpm_full_scale: float = 35.0
    rmssd_full_scale: float = 0.70
    bpm_weight: float = 0.55
    rmssd_weight: float = 0.45
    elevated_at: float = 50.0
    overload_at: float = 75.0
    hysteresis: float = 5.0


@dataclass(frozen=True)
class ContextConfig:
    poll_interval_s: float = 2.0
    command_timeout_s: float = 1.5
    switch_window_s: float = 60.0
    permission_retry_s: float = 30.0


@dataclass(frozen=True)
class AiConfig:
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    max_words: int = 14
    connect_timeout_s: float = 3.0
    read_timeout_s: float = 8.0
    min_interval_s: float = 8.0
    refresh_interval_s: float = 45.0
    high_switch_rate: int = 10
    # False: plain Turkish sentences. True: the English RoboCop persona.
    tactical: bool = False

    @classmethod
    def from_env(cls) -> "AiConfig":
        return cls(
            api_key=os.environ.get("BIOHUD_API_KEY", "").strip(),
            base_url=(os.environ.get("BIOHUD_BASE_URL", "").strip() or cls.base_url).rstrip("/"),
            model=os.environ.get("BIOHUD_MODEL", "").strip() or cls.model,
        )


@dataclass(frozen=True)
class AiSharing:
    """What the user agreed to send to the AI provider. Nothing by default."""

    vitals: bool = False
    body: bool = False
    app: bool = False
    title: bool = False
    daily: bool = False


@dataclass(frozen=True)
class InterventionConfig:
    cooldown_s: float = 60.0
    mute_s: float = 3600.0
    duck_volume: int = 20
    duck_duration_s: float = 2.5
    restore_duration_s: float = 4.0
    ramp_steps: int = 10
    recovery_s: float = 30.0
    # Without a usable pulse for this long, or at the latest after `max_active_s`,
    # the volume goes back up whatever the state is.
    signal_lost_s: float = 10.0
    max_active_s: float = 300.0
    # A larger difference means the user moved the volume; we then let go of it.
    user_change_tolerance: int = 4


@dataclass(frozen=True)
class HudTheme:
    width: int = 500
    height: int = 230
    margin: int = 18
    repaint_ms: int = 33
    waveform_span_s: float = 6.0
    # Drawing slightly behind real time hides the filter's unsettled edge and
    # lets the trace scroll smoothly between DSP updates.
    waveform_delay_s: float = 0.45
    pulse_duration_s: float = 6.0
    font_families: tuple[str, ...] = ("Menlo", "Consolas", "DejaVu Sans Mono", "Courier New")
    background: tuple[int, int, int, int] = (4, 12, 18, 238)
    tactical: bool = False
    text: str = "#D8F6FF"
    muted: str = "#7FA3B0"
    colors: dict[Status, str] = field(
        default_factory=lambda: {
            Status.NO_TARGET: "#8A9BA5",
            Status.CALIBRATING: "#35D0FF",
            Status.OPTIMAL: "#3DFFA2",
            Status.ELEVATED: "#FFC23D",
            Status.OVERLOAD: "#FF4355",
        }
    )


@dataclass(frozen=True)
class LightingConfig:
    """All luminance values are CIELAB L* on a 0-100 scale."""

    max_frame_delta: float = 2.0
    max_drift: float = 3.5
    reference_tau_s: float = 2.0
    settle_s: float = 2.0
    min_luma: float = 12.0
    max_luma: float = 95.0


@dataclass(frozen=True)
class AppearanceConfig:
    # Skin and hair change slowly; twice a second is plenty for a stable median.
    analysis_interval_s: float = 0.5
    median_window_s: float = 60.0
    min_ipd_px: float = 45.0

    # Eyes. Closure is relative to the user's own open-eye aspect ratio:
    # fully closed reads about `closed_ear_fraction` of it.
    perclos_window_s: float = 60.0
    perclos_min_observed_s: float = 20.0
    perclos_threshold: float = 0.15
    closed_ear_fraction: float = 0.35
    closure_level: float = 0.80
    open_ear_window_s: float = 300.0
    open_ear_range: tuple[float, float] = (0.18, 0.45)
    blink_close_fraction: float = 0.65
    blink_open_fraction: float = 0.78
    max_blink_s: float = 0.6
    low_blink_rate: float = 5.0
    max_eye_yaw_deg: float = 25.0
    max_eye_pitch_deg: float = 22.0

    # Hairline, measured only this close to the user's neutral head pose.
    max_hair_angle_deg: float = 8.0
    min_hair_columns: float = 0.45

    # Posture. Deviations are measured from the first seconds of the session.
    posture_baseline_s: float = 30.0
    posture_alert_s: float = 45.0
    posture_recovery_s: float = 3.0
    posture_face_lost_s: float = 10.0
    lean_limit: float = 0.22
    drop_limit: float = 0.55
    # Distances and angles are unreliable on a turned head; posture then pauses.
    max_posture_yaw_deg: float = 25.0
    roll_limit_deg: float = 13.0
    pitch_limit_deg: float = 16.0


@dataclass(frozen=True)
class StorageConfig:
    db_path: Path = field(default_factory=lambda: Path.home() / ".bio_hud" / "biometrics.db")
    snapshot_interval_s: float = 60.0
    # Days of history needed before a 7-day / 30-day baseline is trusted.
    min_days_7d: int = 3
    min_days_30d: int = 7


@dataclass(frozen=True)
class CareConfig:
    """Percentages are changes of today's average against a personal baseline."""

    min_samples_today: int = 5
    hairline_tolerance_pct: float = 5.0
    hair_density_drop_pct: float = 5.0
    undereye_tolerance_pct: float = 15.0
    redness_tolerance_pct: float = 12.0
    texture_tolerance_pct: float = 25.0
    perclos_spike_pct: float = 50.0
    posture_score_floor: float = 70.0
    low_blink_rate: float = 6.0
    stress_load: float = 50.0
    rmssd_drop_pct: float = 15.0
    bpm_rise_pct: float = 10.0


@dataclass(frozen=True)
class BreakConfig:
    """Reminder after a long stretch in front of the screen."""

    work_s: float = 50 * 60.0
    # Being away this long counts as a break.
    rest_s: float = 3 * 60.0
    reminder_s: float = 2 * 60.0
    snooze_s: float = 15 * 60.0


@dataclass(frozen=True)
class TypingConfig:
    poll_s: float = 0.01
    window_s: float = 10 * 60.0
    # Longer pauses are thinking, not rhythm.
    max_pause_s: float = 1.0
    min_keys: int = 150


@dataclass(frozen=True)
class FlowConfig:
    enter_s: float = 20 * 60.0
    # No raised pulse for this long before flow begins.
    calm_s: float = 5 * 60.0
    min_keys: int = 150
    enter_idle_s: float = 60.0
    max_idle_s: float = 3 * 60.0
    detour_s: float = 20.0
    # Even flow ends, so a break reminder can get through.
    max_flow_s: float = 90 * 60.0


@dataclass(frozen=True)
class FatigueConfig:
    sample_s: float = 10 * 60.0
    min_samples: int = 3
    max_samples: int = 30
    # Relative and absolute rise of the share of delete presses.
    error_rise: float = 0.30
    min_error_rise: float = 0.02
    hrv_drop: float = 0.15
    # Used only while HRV cannot be measured.
    bpm_rise: float = 6.0
    confirm_s: float = 120.0
    show_s: float = 180.0
    cooldown_s: float = 30 * 60.0


@dataclass(frozen=True)
class VoiceConfig:
    turkish_voices: tuple[str, ...] = ("Yelda",)
    english_voices: tuple[str, ...] = ("Daniel", "Alex", "Samantha")
    # The lower pitch slows speech down again.
    words_per_minute: int = 190
    pitch: float = 0.84
    posture_after_s: float = 120.0
    cooldown_s: float = 10 * 60.0
    # With spoken cues other sound is lowered less, or the voice would vanish too.
    duck_volume: int = 40
    duck_lead_s: float = 2.0
    focus_sound_volume: float = 0.12


@dataclass(frozen=True)
class CheckInConfig:
    hold_s: float = 3.0
    max_angle_deg: float = 7.0
    max_pitch_deg: float = 12.0
    min_ipd_px: float = 45.0


@dataclass(frozen=True)
class AppConfig:
    vision: VisionConfig = field(default_factory=VisionConfig)
    dsp: DspConfig = field(default_factory=DspConfig)
    stress: StressConfig = field(default_factory=StressConfig)
    lighting: LightingConfig = field(default_factory=LightingConfig)
    appearance: AppearanceConfig = field(default_factory=AppearanceConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    care: CareConfig = field(default_factory=CareConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    ai: AiConfig = field(default_factory=AiConfig.from_env)
    interventions: InterventionConfig = field(default_factory=InterventionConfig)
    breaks: BreakConfig = field(default_factory=BreakConfig)
    typing: TypingConfig = field(default_factory=TypingConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    fatigue: FatigueConfig = field(default_factory=FatigueConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    checkin: CheckInConfig = field(default_factory=CheckInConfig)
    theme: HudTheme = field(default_factory=HudTheme)
