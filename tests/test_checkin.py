from __future__ import annotations

import stat
import zipfile
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from bio_hud.config import CheckInConfig, StorageConfig
from bio_hud.storage.checkins import CheckInStore
from bio_hud.storage.longitudinal_db import LongitudinalDatabase
from bio_hud.vision.checkin import CheckInCapture, align_face
from bio_hud.vision.face_tracker import LEFT_IRIS, RIGHT_IRIS

STABLE = SimpleNamespace(lighting_stable=True)
FRAME = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)


def look(yaw=0.0, roll=0.0, pitch=0.0, moving=False, found=True):
    landmarks = np.zeros((478, 3))
    landmarks[RIGHT_IRIS, :2] = (0.45, 0.4)
    landmarks[LEFT_IRIS, :2] = (0.55, 0.4)
    pose = SimpleNamespace(yaw=yaw, roll=roll, pitch=pitch)
    return SimpleNamespace(
        face_found=found, landmarks=landmarks, pose=pose, ipd_px=64.0, motion_corrupted=moving
    )


def test_photo_after_three_steady_seconds():
    capture = CheckInCapture(CheckInConfig())
    assert capture.process(FRAME, look(), STABLE, 0).photo is None
    assert capture.process(FRAME, look(), STABLE, 2.9).photo is None
    assert capture.process(FRAME, look(), STABLE, 3.0).photo.shape == (600, 480, 3)


@pytest.mark.parametrize(
    "bad", [{"yaw": 15}, {"roll": 15}, {"pitch": 20}, {"moving": True}, {"found": False}]
)
def test_looking_away_starts_over(bad):
    capture = CheckInCapture(CheckInConfig())
    capture.process(FRAME, look(), STABLE, 0)
    assert capture.process(FRAME, look(**bad), STABLE, 2).progress == 0
    assert capture.process(FRAME, look(), STABLE, 3.5).photo is None


def test_photos_of_tilted_and_distant_faces_line_up():
    """Coloured dots on the pupils must land on the same two places."""
    for right, left in (((280, 200), (360, 200)), ((300, 220), (350, 240))):
        frame = np.zeros((480, 640, 3), np.uint8)
        for (x, y), color in ((right, (0, 0, 255)), (left, (0, 255, 0))):
            frame[y - 3 : y + 4, x - 3 : x + 4] = color
        photo = align_face(frame, np.array(right, float), np.array(left, float))
        for channel, expected in ((2, (165, 260)), (1, (315, 260))):
            rows, columns = np.nonzero(photo[..., channel] > 200)
            assert (columns.mean(), rows.mean()) == pytest.approx(expected, abs=2)


@pytest.fixture
def store(tmp_path):
    store = CheckInStore(tmp_path / "checkins")
    for back in (40, 10, 0):
        store.save(date.today() - timedelta(days=back), FRAME)
    return store


def test_photos_are_private_and_listed_in_order(store):
    days = store.days()
    assert days == sorted(days)
    assert len(days) == 3
    assert stat.S_IMODE(store.path(days[0]).stat().st_mode) == 0o600


def test_retention_and_deletion_cover_photos(store):
    store.prune(0)
    assert len(store.days()) == 3
    store.prune(30)
    assert len(store.days()) == 2
    store.delete_all()
    assert store.days() == []


def test_export_contains_photos(store, tmp_path):
    database = LongitudinalDatabase(StorageConfig(db_path=tmp_path / "test.db"))
    database.export(tmp_path / "out.zip", [store.path(day) for day in store.days()])
    database.close()
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        assert sum(name.startswith("yuz/") for name in archive.namelist()) == 3
