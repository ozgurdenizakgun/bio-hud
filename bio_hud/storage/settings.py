"""Small per-user settings file kept next to the database."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Optional

from bio_hud.config import AiSharing

log = logging.getLogger(__name__)

# Calls and presentations, where a change of volume would disturb.
DEFAULT_EXCLUDED_APPS = ("zoom", "Teams", "FaceTime", "Webex", "Discord", "Keynote", "PowerPoint")

_SWITCHES = (
    "guide_seen",
    "lower_volume",
    "experimental",
    "screen_light",
    "typing",
    "voice",
    "focus_sound",
    "checkin",
)


@dataclass
class UserSettings:
    guide_seen: bool = False
    lower_volume: bool = False
    # Skin and hair measurements.
    experimental: bool = False
    # Optional features; each reads something new or makes a sound, so all start off.
    screen_light: bool = False
    typing: bool = False
    voice: bool = False
    focus_sound: bool = False
    checkin: bool = False
    checkin_skipped: str = ""
    # Error rates of calm typing, the personal normal of the fatigue warning.
    typing_samples: list[float] = field(default_factory=list)
    # Top left corner of the HUD after it was dragged; None is the default corner.
    hud_position: Optional[list[int]] = None
    # Days of history to keep; 0 keeps everything.
    retention_days: int = 0
    excluded_apps: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDED_APPS))
    # Reference eye distance in pixels, per camera index.
    posture_ipd: dict[str, float] = field(default_factory=dict)
    baseline_bpm: Optional[float] = None
    baseline_rmssd: Optional[float] = None
    baseline_date: str = ""
    # Address the consent below was given for; another address needs a new answer.
    ai_provider: str = ""
    ai_sharing: AiSharing = field(default_factory=AiSharing)

    def sharing_for(self, provider: str) -> AiSharing:
        return self.ai_sharing if self.ai_provider == provider else AiSharing()

    def excludes(self, app: str) -> bool:
        name = app.casefold()
        return any(entry.casefold() in name for entry in self.excluded_apps if entry)

    @classmethod
    def load(cls, path: Path) -> "UserSettings":
        """A missing file or damaged value yields the default, never more sharing."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError):
            data = None
        if not isinstance(data, dict):
            log.warning("Ignoring unreadable settings file")
            return cls()

        def number(value: object) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0

        settings = cls()
        for name in _SWITCHES:
            setattr(settings, name, data.get(name) is True)
        for name in ("baseline_bpm", "baseline_rmssd"):
            if number(data.get(name)):
                setattr(settings, name, float(data[name]))
        for name in ("baseline_date", "ai_provider", "checkin_skipped"):
            if isinstance(data.get(name), str):
                setattr(settings, name, data[name])
        if number(data.get("retention_days")):
            settings.retention_days = int(data["retention_days"])
        if isinstance(data.get("excluded_apps"), list):
            settings.excluded_apps = [a for a in data["excluded_apps"] if isinstance(a, str)]
        if isinstance(data.get("typing_samples"), list):
            settings.typing_samples = [
                float(rate) for rate in data["typing_samples"] if number(rate) or rate == 0
            ]
        position = data.get("hud_position")
        if (
            isinstance(position, list)
            and len(position) == 2
            and all(type(value) is int and abs(value) < 100_000 for value in position)
        ):
            settings.hud_position = position
        if isinstance(data.get("posture_ipd"), dict):
            settings.posture_ipd = {
                camera: float(ipd) for camera, ipd in data["posture_ipd"].items() if number(ipd)
            }
        if isinstance(data.get("ai_sharing"), dict):
            settings.ai_sharing = AiSharing(
                **{f.name: data["ai_sharing"].get(f.name) is True for f in fields(AiSharing)}
            )
        return settings

    def save(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            temporary.write_text(
                json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
        except OSError:
            log.exception("Could not save settings")
