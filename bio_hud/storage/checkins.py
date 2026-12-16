"""Daily face photos on disk, readable by the owner only."""

from __future__ import annotations

import os
import re
from datetime import date, timedelta
from pathlib import Path

import cv2
import numpy as np


class CheckInStore:
    """One JPEG per day, named after the day."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder.expanduser()

    def path(self, day: date) -> Path:
        return self._folder / f"{day.isoformat()}.jpg"

    def days(self) -> list[date]:
        """Oldest first."""
        if not self._folder.is_dir():
            return []
        names = (path.name for path in self._folder.iterdir())
        return sorted(
            date.fromisoformat(name[:10])
            for name in names
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.jpg", name)
        )

    def save(self, day: date, photo_bgr: np.ndarray) -> None:
        """Store or replace the photo of `day`. Raises OSError on failure."""
        encoded, data = cv2.imencode(".jpg", photo_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not encoded:
            raise OSError("could not encode the photo")
        self._folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = self.path(day)
        temporary = target.with_suffix(".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "wb") as file:
            file.write(data.tobytes())
        os.replace(temporary, target)

    def prune(self, retention_days: int) -> None:
        """Keep the last `retention_days` days; 0 keeps everything."""
        if retention_days:
            first = date.today() - timedelta(days=retention_days)
            for day in self.days():
                if day < first:
                    self.path(day).unlink(missing_ok=True)

    def delete_all(self) -> None:
        for day in self.days():
            self.path(day).unlink(missing_ok=True)
