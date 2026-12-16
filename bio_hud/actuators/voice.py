"""Short spoken cues in a low, flat voice. Offline: the macOS speech synthesizer."""

from __future__ import annotations

import logging
import queue
import re
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Callable, Optional

from bio_hud.config import VoiceConfig

log = logging.getLogger(__name__)


def lower_pitch(path: Path, factor: float) -> None:
    """Deepen a WAV file by playing its samples more slowly."""
    with wave.open(str(path), "rb") as source:
        parameters, frames = source.getparams(), source.readframes(source.getnframes())
    with wave.open(str(path), "wb") as target:
        target.setparams(parameters)
        target.setframerate(round(parameters.framerate * factor))
        target.writeframes(frames)


class Voice:
    """One sentence at a time on a daemon thread; `on_finished` runs on that thread."""

    def __init__(self, config: VoiceConfig, tactical: bool, on_finished: Callable[[], None]):
        self._config = config
        self._preferred = config.english_voices if tactical else config.turkish_voices
        self._on_finished = on_finished
        self._pending: queue.Queue[Optional[tuple[str, float]]] = queue.Queue()
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen[bytes]] = None
        self._stopped = threading.Event()
        self._name: Optional[str] = None
        self._thread = threading.Thread(target=self._run, name="voice", daemon=True)

    def find(self) -> Optional[str]:
        """Name of the first preferred voice on this Mac."""
        if self._name is None and sys.platform == "darwin":
            try:
                listing = subprocess.run(
                    ["say", "-v", "?"], capture_output=True, text=True, timeout=5, check=False
                ).stdout
            except (OSError, subprocess.TimeoutExpired):
                return None
            for name in self._preferred:
                if re.search(rf"^{re.escape(name)}\b", listing, flags=re.MULTILINE):
                    self._name = name
                    break
        return self._name

    def start(self) -> None:
        self._thread.start()

    def say(self, text: str, delay_s: float = 0.0) -> None:
        """Speak after `delay_s`, which leaves time for other sound to fade."""
        self._pending.put((text, delay_s))

    def stop(self) -> None:
        self._stopped.set()
        self._pending.put(None)
        with self._lock:
            if self._process is not None:
                self._process.terminate()

    def render(self, text: str, path: Path) -> bool:
        name = self.find()
        if name is None:
            return False
        command = ["say", "-v", name, "-r", str(self._config.words_per_minute), "-o", str(path)]
        # The text goes through stdin, so it can never be read as an option.
        done = subprocess.run(
            [*command, "--data-format=LEI16@22050", "-f", "-"],
            input=text.encode("utf-8"),
            capture_output=True,
            timeout=15,
            check=False,
        )
        if done.returncode != 0:
            return False
        lower_pitch(path, self._config.pitch)
        return True

    def _run(self) -> None:
        while True:
            item = self._pending.get()
            if item is None:
                return
            text, delay_s = item
            try:
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "cue.wav"
                    if self.render(text, path) and not self._stopped.wait(delay_s):
                        self._play(path)
            except (OSError, wave.Error, subprocess.SubprocessError):
                log.exception("Could not speak")
            if not self._stopped.is_set():
                self._on_finished()

    def _play(self, path: Path) -> None:
        with self._lock:
            if self._stopped.is_set():
                return
            self._process = subprocess.Popen(["afplay", str(path)])
        self._process.wait(timeout=60)
        with self._lock:
            self._process = None
