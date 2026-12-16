"""Frontmost application/window lookup and context-switch velocity."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

from bio_hud.config import ContextConfig

log = logging.getLogger(__name__)

IDE = "ide"
BROWSER = "browser"
SOCIAL = "social"
MEDIA = "media"
OTHER = "other"

_APP_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        SOCIAL,
        (
            "slack",
            "discord",
            "telegram",
            "whatsapp",
            "messages",
            "teams",
            "messenger",
            "signal",
            "twitter",
            "instagram",
        ),
    ),
    (MEDIA, ("spotify", "music", "vlc", "netflix", "quicktime", "podcasts", "iina", "apple tv")),
    (
        IDE,
        (
            "code",
            "cursor",
            "xcode",
            "pycharm",
            "intellij",
            "webstorm",
            "clion",
            "goland",
            "android studio",
            "visual studio",
            "sublime",
            "vim",
            "emacs",
            "zed",
            "terminal",
            "iterm",
            "warp",
            "ghostty",
            "kitty",
            "alacritty",
            "konsole",
            "powershell",
            "cmd.exe",
        ),
    ),
    (
        BROWSER,
        ("safari", "chrome", "chromium", "firefox", "edge", "brave", "arc", "opera", "vivaldi"),
    ),
)
_SOCIAL_TITLE = re.compile(
    r"\b(twitter|reddit|instagram|facebook|tiktok|linkedin|whatsapp|discord)\b|/ X\b", re.I
)
_MEDIA_TITLE = re.compile(r"\b(youtube|netflix|twitch|spotify|prime video)\b", re.I)
# Unread counters, spinners and "modified" dots change without any switching.
_TITLE_NOISE = re.compile(r"^(?:\(\d+\+?\)|[^\w(\[/~.]|\s)+")

_MAC_SCRIPT = """
tell application "System Events"
    set frontProcess to first application process whose frontmost is true
    set appName to displayed name of frontProcess
    set windowTitle to ""
    try
        set windowTitle to name of (first window of frontProcess whose value of attribute "AXMain" is true)
    on error
        try
            set windowTitle to name of front window of frontProcess
        end try
    end try
    if windowTitle is missing value then set windowTitle to ""
end tell
return appName & linefeed & windowTitle
"""


@dataclass(frozen=True)
class WindowContext:
    app: str = ""
    title: str = ""
    category: str = OTHER
    switch_rate: int = 0


def categorize(app: str, title: str) -> str:
    name = app.lower()
    category = OTHER
    for candidate, keywords in _APP_CATEGORIES:
        if any(re.search(rf"\b{re.escape(word)}\b", name) for word in keywords):
            category = candidate
            break
    if category == BROWSER:
        if _SOCIAL_TITLE.search(title):
            return SOCIAL
        if _MEDIA_TITLE.search(title):
            return MEDIA
    return category


class WindowWatcher:
    """Call `poll` periodically from one background thread."""

    def __init__(
        self,
        config: ContextConfig,
        probe: Optional[Callable[[], Optional[tuple[str, str]]]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._clock = clock
        self._probe = probe or self._platform_probe()
        self._switches: deque[float] = deque()
        self._last_key: Optional[tuple[str, str]] = None
        self._last_context = WindowContext()
        self._system_events_retry_at = 0.0

    def poll(self) -> WindowContext:
        now = self._clock()
        try:
            found = self._probe()
        except Exception:  # A third-party probe must never end the polling loop.
            log.debug("Window probe failed", exc_info=True)
            found = None

        app, title = found if found else (self._last_context.app, self._last_context.title)
        category = categorize(app, title)
        if found:
            # Tab changes count in browsers only; elsewhere titles change by themselves.
            tabbed = categorize(app, "") == BROWSER
            key = (app, _TITLE_NOISE.sub("", title) if tabbed else "")
            if self._last_key is not None and key != self._last_key:
                self._switches.append(now)
            self._last_key = key
        while self._switches and self._switches[0] < now - self._config.switch_window_s:
            self._switches.popleft()

        per_minute = round(len(self._switches) * 60.0 / self._config.switch_window_s)
        self._last_context = WindowContext(app, title, category, per_minute)
        return self._last_context

    def _platform_probe(self) -> Callable[[], Optional[tuple[str, str]]]:
        if sys.platform == "darwin":
            return self._probe_macos
        if sys.platform == "win32":
            return self._probe_windows
        return self._probe_linux

    def _run(self, *command: str) -> Optional[str]:
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self._config.command_timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0:
            log.debug("%s failed: %s", command[0], result.stderr.strip())
            return None
        return result.stdout.strip("\n")

    def _probe_macos(self) -> Optional[tuple[str, str]]:
        now = self._clock()
        if now >= self._system_events_retry_at:
            output = self._run("osascript", "-e", _MAC_SCRIPT)
            if output:
                app, _, title = output.partition("\n")
                return app.strip(), title.strip()
            # Usually a missing Automation permission; avoid hammering the prompt.
            self._system_events_retry_at = now + self._config.permission_retry_s
            log.info("System Events unavailable; using application name only")
        return self._probe_launch_services()

    def _probe_launch_services(self) -> Optional[tuple[str, str]]:
        """Application name without any privacy permission."""
        front = self._run("lsappinfo", "front")
        if not front:
            return None
        info = self._run("lsappinfo", "info", "-only", "name", front.strip())
        # Either `"Safari" ASN:...` or `"LSDisplayName"="Safari"`, depending on macOS.
        match = re.match(r'\s*(?:"\w+"\s*=\s*)?"([^"]+)"', info or "")
        return (match.group(1), "") if match else None

    def _probe_windows(self) -> Optional[tuple[str, str]]:
        import pygetwindow

        window = pygetwindow.getActiveWindow()
        if window is None or not window.title:
            return None
        # Windows titles end with the application name: "file.py - Visual Studio Code".
        title = window.title
        return re.split(r"\s[-–—]\s", title)[-1].strip(), title

    def _probe_linux(self) -> Optional[tuple[str, str]]:
        if shutil.which("xdotool"):
            title = self._run("xdotool", "getactivewindow", "getwindowname")
            if title is not None:
                app = self._run("xdotool", "getactivewindow", "getwindowclassname")
                return app or re.split(r"\s[-–—]\s", title)[-1].strip(), title
        if shutil.which("wmctrl") and shutil.which("xprop"):
            active = self._run("xprop", "-root", "_NET_ACTIVE_WINDOW") or ""
            match = re.search(r"0x[0-9a-fA-F]+", active)
            if match:
                active_id = int(match.group(0), 16)
                for line in (self._run("wmctrl", "-lx") or "").splitlines():
                    fields = line.split(None, 4)
                    if len(fields) >= 4 and int(fields[0], 16) == active_id:
                        return fields[2].split(".")[-1], fields[4] if len(fields) > 4 else ""
        return None
