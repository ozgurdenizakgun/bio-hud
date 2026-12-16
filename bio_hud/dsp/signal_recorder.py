"""One minute of colour numbers for finding out why a pulse is not read. No images."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Optional

import numpy as np

REGIONS = ("forehead", "left_cheek", "right_cheek", "background")
_HEADER = ("seconds", "moving", "ipd_px", "yaw", "pitch") + tuple(
    f"{region}_{channel}" for region in (*REGIONS, "screen") for channel in "rgb"
)


class SignalRecorder:
    """Collects one row per frame and writes a CSV when the time is up."""

    def __init__(self, path: Path, seconds: float = 60.0) -> None:
        self._path = path
        self._seconds = seconds
        self._rows: list[list[str]] = []
        self._started: Optional[float] = None

    def add(
        self,
        timestamp: float,
        moving: bool,
        geometry: tuple[float, float, float],
        colors: dict[str, np.ndarray],
        screen: Optional[np.ndarray],
    ) -> bool:
        """Return True once the recording is complete and saved. Raises OSError."""
        if self._started is None:
            self._started = timestamp
        elapsed = timestamp - self._started
        row = [f"{elapsed:.4f}", str(int(moving)), *(f"{value:.2f}" for value in geometry)]
        for color in [colors.get(region) for region in REGIONS] + [screen]:
            row += ["", "", ""] if color is None else [f"{value:.5f}" for value in color]
        self._rows.append(row)
        if elapsed < self._seconds:
            return False
        self._write()
        return True

    def _write(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(_HEADER)
            writer.writerows(self._rows)
