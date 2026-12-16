from __future__ import annotations

import csv
import io
import json
import stat
import time
import zipfile
from datetime import date, datetime, timedelta

import pytest

from bio_hud.config import AiSharing, StorageConfig
from bio_hud.storage.longitudinal_db import LongitudinalDatabase, Prescription, SessionSnapshot
from bio_hud.storage.settings import UserSettings


@pytest.fixture
def database(tmp_path):
    database = LongitudinalDatabase(StorageConfig(db_path=tmp_path / "test.db"))
    for back in range(99, -1, -1):
        moment = datetime.now() - timedelta(days=back)
        database.add_snapshot(SessionSnapshot(moment.timestamp(), bpm=70, posture_score=81.25))
    yield database
    database.close()


def test_history_is_kept_until_a_limit_is_chosen(database):
    assert len(database.history(365, date.today())) == 100
    database.set_retention(0)
    assert len(database.history(365, date.today())) == 100


def test_retention_removes_exactly_the_announced_days(database):
    announced = database.days_before(30)
    database.set_retention(30)
    assert announced == 69
    assert len(database.history(365, date.today())) == 100 - announced


def test_export_holds_every_reading(database, tmp_path):
    database.save_prescriptions(date.today(), [Prescription("posture", "Göz & Duruş", "Dik", "ş")])
    target = tmp_path / "export.zip"
    database.export(target)
    with zipfile.ZipFile(target) as archive:
        text = archive.read("session_snapshots.csv").decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(text)))
        assert "Göz & Duruş" in archive.read("prescription_logs.csv").decode("utf-8-sig")
    assert len(rows) == 100
    assert rows[0]["bpm"] == "70.0"


def test_delete_all_leaves_nothing_in_the_files(database, tmp_path):
    database.save_prescriptions(date.today(), [Prescription("x", "y", "BENZERSIZ", "z")])
    database.delete_all()
    assert database.history(365, date.today()) == []
    assert all(b"BENZERSIZ" not in path.read_bytes() for path in tmp_path.glob("test.db*"))
    database.add_snapshot(SessionSnapshot(time.time(), bpm=60))
    assert len(database.history(1, date.today())) == 1


def test_advice_of_retired_rules_is_hidden(database):
    today = date.today()
    items = [Prescription("hair_protocol", "a", "b", "c"), Prescription("posture", "a", "b", "c")]
    database.save_prescriptions(today, items)
    assert [item.code for item in database.prescriptions(today)] == ["posture"]


def test_settings_round_trip_and_stay_private(tmp_path):
    path = tmp_path / "settings.json"
    settings = UserSettings(
        lower_volume=True,
        retention_days=90,
        baseline_bpm=64.0,
        ai_provider="https://a",
        ai_sharing=AiSharing(vitals=True),
    )
    settings.save(path)
    assert UserSettings.load(path) == settings
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_consent_belongs_to_one_provider():
    settings = UserSettings(ai_provider="https://a", ai_sharing=AiSharing(vitals=True))
    assert settings.sharing_for("https://a").vitals
    assert settings.sharing_for("https://b") == AiSharing()


@pytest.mark.parametrize(
    "content",
    ["", "[]", "{", json.dumps({"ai_sharing": {"title": "yes", "app": 1}, "lower_volume": 1})],
)
def test_damaged_settings_never_turn_anything_on(tmp_path, content):
    path = tmp_path / "settings.json"
    path.write_text(content)
    assert UserSettings.load(path) == UserSettings()


def test_settings_of_the_previous_version_still_load(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"guide_seen": true, "posture_ipd": {"0": 69.7}}')
    settings = UserSettings.load(path)
    assert settings.guide_seen
    assert settings.posture_ipd == {"0": 69.7}


def test_excluded_apps_match_part_of_the_name():
    settings = UserSettings(excluded_apps=["zoom", "Teams"])
    assert settings.excludes("zoom.us")
    assert settings.excludes("Microsoft Teams")
    assert not settings.excludes("Safari")
    assert not settings.excludes("")
