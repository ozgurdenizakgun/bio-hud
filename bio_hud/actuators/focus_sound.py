"""Quiet brown noise for concentration."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QObject, QUrl, QVariantAnimation
from PyQt6.QtMultimedia import QSoundEffect
from scipy.signal import lfilter

_RATE = 44100
_SECONDS = 20
_OVERLAP_S = 1.0


def brown_noise(seconds: float = _SECONDS, seed: int = 0) -> np.ndarray:
    """Stereo int16 samples whose end runs seamlessly into the start."""
    overlap = int(_OVERLAP_S * _RATE)
    length = int(seconds * _RATE)
    white = np.random.default_rng(seed).normal(size=(length + overlap, 2))
    # A leaky sum falls by 6 dB per octave without wandering off.
    noise = lfilter([1.0], [1.0, -0.995], white, axis=0)
    fade = np.linspace(0.0, 1.0, overlap)[:, None]
    noise[:overlap] = noise[:overlap] * np.sqrt(fade) + noise[length:] * np.sqrt(1.0 - fade)
    noise = noise[:length]
    return np.round(noise / np.abs(noise).max() * 0.8 * 32767).astype("<i2")


class FocusSound(QObject):
    def __init__(self, folder: Path, volume: float) -> None:
        super().__init__()
        self._path = folder / "focus.wav"
        self._volume = volume
        self._effect: QSoundEffect | None = None
        self._fade = QVariantAnimation(self)
        self._fade.setDuration(3000)
        self._fade.valueChanged.connect(self._apply)
        self._fade.finished.connect(self._on_faded)
        self._playing = False

    @property
    def playing(self) -> bool:
        return self._playing

    def set_playing(self, playing: bool) -> None:
        if playing == self._playing:
            return
        self._playing = playing
        if playing and self._effect is None:
            self._write_file()
            self._effect = QSoundEffect(self)
            self._effect.setSource(QUrl.fromLocalFile(str(self._path)))
            self._effect.setLoopCount(QSoundEffect.Loop.Infinite.value)
            self._effect.setVolume(0.0)
        if playing:
            self._effect.play()
        self._fade.stop()
        self._fade.setStartValue(float(self._effect.volume()))
        self._fade.setEndValue(self._volume if playing else 0.0)
        self._fade.start()

    def stop(self) -> None:
        self._fade.stop()
        self._playing = False
        if self._effect is not None:
            self._effect.stop()

    def _apply(self, volume: float) -> None:
        self._effect.setVolume(volume)

    def _on_faded(self) -> None:
        if not self._playing:
            self._effect.stop()

    def _write_file(self) -> None:
        if self._path.exists():
            return
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with wave.open(str(self._path), "wb") as target:
            target.setnchannels(2)
            target.setsampwidth(2)
            target.setframerate(_RATE)
            target.writeframes(brown_noise().tobytes())
