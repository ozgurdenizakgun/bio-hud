"""Thread-safe SQLite store: snapshots, daily baselines and prescriptions."""

from __future__ import annotations

import csv
import io
import os
import sqlite3
import threading
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, fields
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

from bio_hud.config import StorageConfig


@dataclass(frozen=True)
class SessionSnapshot:
    """One row of `session_snapshots`; None marks a metric that was not valid."""

    timestamp: float
    bpm: Optional[float] = None
    rmssd: Optional[float] = None
    stress: Optional[float] = None
    perclos: Optional[float] = None
    undereye_darkness: Optional[float] = None
    undereye_puffiness: Optional[float] = None
    skin_redness: Optional[float] = None
    skin_texture: Optional[float] = None
    hairline_ratio: Optional[float] = None
    hair_density: Optional[float] = None
    posture_score: Optional[float] = None
    blink_rate: Optional[float] = None


METRICS: tuple[str, ...] = tuple(f.name for f in fields(SessionSnapshot) if f.name != "timestamp")

# Priority of "nothing unusual" reminders, which make way for real findings.
ROUTINE_PRIORITY = 5

# Rules of earlier versions that named products or tests. Their rows are kept for the
# user's export but never shown.
_RETIRED_CODES = (
    "hair_protocol",
    "hair_bloodwork",
    "undereye_puffiness",
    "undereye_darkness",
    "skin_redness",
    "skin_texture",
    "skin_daily",
)
_TABLES = ("session_snapshots", "daily_summaries", "prescription_logs")

# Smallest denominator for percentage deltas. Metrics that sit near zero would
# otherwise turn measurement noise into changes of several hundred percent.
_DELTA_FLOOR: dict[str, float] = {
    "perclos": 0.05,
    "undereye_darkness": 5.0,
    "undereye_puffiness": 10.0,
    "skin_redness": 5.0,
    "skin_texture": 0.05,
    "stress": 20.0,
    "hair_density": 5.0,
}


@dataclass(frozen=True)
class MetricSummary:
    average: Optional[float] = None
    samples: int = 0
    baseline_7d: Optional[float] = None
    baseline_30d: Optional[float] = None
    delta_7d: Optional[float] = None
    delta_30d: Optional[float] = None


@dataclass(frozen=True)
class Prescription:
    """`code` identifies the rule, so a rule appears at most once per day."""

    code: str
    category: str
    title: str
    details: str
    priority: int = 3
    id: int = 0
    completed: bool = False


_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS session_snapshots (
    id INTEGER PRIMARY KEY,
    timestamp REAL NOT NULL,
    {", ".join(f"{name} REAL" for name in METRICS)}
);
CREATE INDEX IF NOT EXISTS idx_snapshots_timestamp ON session_snapshots(timestamp);
CREATE TABLE IF NOT EXISTS daily_summaries (
    date TEXT NOT NULL,
    metric TEXT NOT NULL,
    average REAL NOT NULL,
    samples INTEGER NOT NULL,
    baseline_7d REAL,
    baseline_30d REAL,
    delta_7d REAL,
    delta_30d REAL,
    PRIMARY KEY (date, metric)
);
CREATE TABLE IF NOT EXISTS prescription_logs (
    id INTEGER PRIMARY KEY,
    date TEXT NOT NULL,
    code TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    details TEXT NOT NULL,
    priority INTEGER NOT NULL,
    enriched INTEGER NOT NULL DEFAULT 0,
    completed INTEGER NOT NULL DEFAULT 0,
    UNIQUE (date, code)
);
"""


def _percent_change(metric: str, value: float, baseline: Optional[float]) -> Optional[float]:
    if baseline is None:
        return None
    scale = max(abs(baseline), _DELTA_FLOOR.get(metric, 1e-6))
    return 100.0 * (value - baseline) / scale


class LongitudinalDatabase:
    """One connection guarded by a lock; every method may be called from any thread."""

    def __init__(self, config: StorageConfig) -> None:
        self._config = config
        path = config.db_path.expanduser()
        # Health data: readable by the owner only.
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        self._lock = threading.RLock()
        self._retention_days = 0
        self._pruned_on: Optional[date] = None
        self._connection = sqlite3.connect(path, check_same_thread=False, timeout=5.0)
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=NORMAL")
            # Deleted health data is overwritten, not just unlinked.
            self._connection.execute("PRAGMA secure_delete=ON")
            self._connection.executescript(_SCHEMA)
            self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        """Bring a database from an earlier version up to date, keeping its rows."""
        rows = self._connection.execute("PRAGMA table_info(session_snapshots)").fetchall()
        existing = {row["name"] for row in rows}
        with self._connection:
            for metric in METRICS:
                if metric not in existing:
                    self._connection.execute(
                        f"ALTER TABLE session_snapshots ADD COLUMN {metric} REAL"
                    )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def add_snapshot(self, snapshot: SessionSnapshot) -> None:
        """Store a reading and refresh the summary of its day."""
        columns = ("timestamp", *METRICS)
        values = [getattr(snapshot, name) for name in columns]
        placeholders = ", ".join("?" * len(columns))
        with self._lock, self._connection:
            self._connection.execute(
                f"INSERT INTO session_snapshots ({', '.join(columns)}) VALUES ({placeholders})",
                values,
            )
            self._refresh_day(datetime.fromtimestamp(snapshot.timestamp).date())
            self._prune(date.today())

    def set_retention(self, days: int) -> None:
        """Keep the last `days` days from now on; 0 keeps everything."""
        with self._lock, self._connection:
            self._retention_days = days
            self._pruned_on = None
            self._prune(date.today())

    def _prune(self, today: date) -> None:
        if not self._retention_days or self._pruned_on == today:
            return
        self._pruned_on = today
        first = today - timedelta(days=self._retention_days)
        start = datetime(first.year, first.month, first.day).timestamp()
        self._connection.execute("DELETE FROM session_snapshots WHERE timestamp < ?", (start,))
        for table in ("daily_summaries", "prescription_logs"):
            self._connection.execute(f"DELETE FROM {table} WHERE date < ?", (first.isoformat(),))

    def days_before(self, days: int) -> int:
        """How many recorded days a retention of `days` would remove."""
        first = date.today() - timedelta(days=days)
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(DISTINCT date) AS n FROM daily_summaries WHERE date < ?",
                (first.isoformat(),),
            ).fetchone()
        return row["n"]

    def delete_all(self) -> None:
        with self._lock:
            with self._connection:
                for table in _TABLES:
                    self._connection.execute(f"DELETE FROM {table}")
            # The write-ahead log would otherwise still hold the old pages.
            self._connection.execute("VACUUM")
            self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def export(self, path: Path, attachments: Iterable[Path] = ()) -> None:
        """Write every table as a CSV file, and the attachments, into one ZIP archive."""
        with self._lock, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for table in _TABLES:
                cursor = self._connection.execute(f"SELECT * FROM {table}")
                text = io.StringIO()
                writer = csv.writer(text)
                writer.writerow([column[0] for column in cursor.description])
                writer.writerows(tuple(row) for row in cursor)
                # The BOM makes Excel read Turkish letters correctly.
                archive.writestr(f"{table}.csv", text.getvalue().encode("utf-8-sig"))
            for attachment in attachments:
                archive.write(attachment, f"yuz/{attachment.name}")

    def _refresh_day(self, day: date) -> None:
        start = datetime(day.year, day.month, day.day)
        aggregates = ", ".join(f"AVG({m}) AS {m}, COUNT({m}) AS {m}_n" for m in METRICS)
        row = self._connection.execute(
            f"SELECT {aggregates} FROM session_snapshots WHERE timestamp >= ? AND timestamp < ?",
            (start.timestamp(), (start + timedelta(days=1)).timestamp()),
        ).fetchone()
        for metric in METRICS:
            average = row[metric]
            if average is None:
                continue
            base_7d = self._baseline(metric, day, 7, self._config.min_days_7d)
            base_30d = self._baseline(metric, day, 30, self._config.min_days_30d)
            self._connection.execute(
                "INSERT OR REPLACE INTO daily_summaries VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    day.isoformat(),
                    metric,
                    average,
                    row[f"{metric}_n"],
                    base_7d,
                    base_30d,
                    _percent_change(metric, average, base_7d),
                    _percent_change(metric, average, base_30d),
                ),
            )

    def _baseline(self, metric: str, day: date, span: int, min_days: int) -> Optional[float]:
        """Mean of the daily averages of the `span` days before `day`."""
        row = self._connection.execute(
            "SELECT AVG(average) AS mean, COUNT(*) AS days FROM daily_summaries "
            "WHERE metric = ? AND date >= ? AND date < ?",
            (metric, (day - timedelta(days=span)).isoformat(), day.isoformat()),
        ).fetchone()
        return row["mean"] if row["days"] >= min_days else None

    def summary(self, day: date) -> dict[str, MetricSummary]:
        """Every metric is present; without data that day, only its baselines are set."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM daily_summaries WHERE date = ?", (day.isoformat(),)
            ).fetchall()
            measured = {row["metric"] for row in rows}
            result = {
                metric: MetricSummary(
                    baseline_7d=self._baseline(metric, day, 7, self._config.min_days_7d),
                    baseline_30d=self._baseline(metric, day, 30, self._config.min_days_30d),
                )
                for metric in METRICS
                if metric not in measured
            }
        for row in rows:
            if row["metric"] in METRICS:
                result[row["metric"]] = MetricSummary(
                    average=row["average"],
                    samples=row["samples"],
                    baseline_7d=row["baseline_7d"],
                    baseline_30d=row["baseline_30d"],
                    delta_7d=row["delta_7d"],
                    delta_30d=row["delta_30d"],
                )
        return result

    def history(self, days: int, until: date) -> list[tuple[date, dict[str, float]]]:
        """Daily averages, newest first; days without data are left out."""
        first = until - timedelta(days=days - 1)
        with self._lock:
            rows = self._connection.execute(
                "SELECT date, metric, average FROM daily_summaries "
                "WHERE date BETWEEN ? AND ? ORDER BY date DESC",
                (first.isoformat(), until.isoformat()),
            ).fetchall()
        grouped: dict[str, dict[str, float]] = {}
        for row in rows:
            grouped.setdefault(row["date"], {})[row["metric"]] = row["average"]
        return [(date.fromisoformat(day), metrics) for day, metrics in grouped.items()]

    def save_prescriptions(self, day: date, items: Iterable[Prescription]) -> None:
        """Insert or refresh; keeps the checkbox state and LLM-written details."""
        items = list(items)
        with self._lock, self._connection:
            current = [item.code for item in items]
            self._connection.execute(
                "DELETE FROM prescription_logs WHERE date = ? AND completed = 0 AND priority = ? "
                f"AND code NOT IN ({', '.join('?' * len(current))})",
                (day.isoformat(), ROUTINE_PRIORITY, *current),
            )
            self._connection.executemany(
                "INSERT INTO prescription_logs (date, code, category, title, details, priority) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (date, code) DO UPDATE SET "
                "priority = excluded.priority, title = excluded.title, "
                "details = CASE WHEN enriched THEN details ELSE excluded.details END",
                [
                    (day.isoformat(), i.code, i.category, i.title, i.details, i.priority)
                    for i in items
                ],
            )

    def enrich_prescriptions(self, day: date, details: dict[str, str]) -> None:
        with self._lock, self._connection:
            self._connection.executemany(
                "UPDATE prescription_logs SET details = ?, enriched = 1 "
                "WHERE date = ? AND code = ?",
                [(text, day.isoformat(), code) for code, text in details.items()],
            )

    def prescriptions(self, day: date) -> list[Prescription]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM prescription_logs WHERE date = ? ORDER BY priority, id",
                (day.isoformat(),),
            ).fetchall()
        return [
            Prescription(
                code=row["code"],
                category=row["category"],
                title=row["title"],
                details=row["details"],
                priority=row["priority"],
                id=row["id"],
                completed=bool(row["completed"]),
            )
            for row in rows
            if row["code"] not in _RETIRED_CODES
        ]

    def set_completed(self, prescription_id: int, completed: bool) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE prescription_logs SET completed = ? WHERE id = ?",
                (int(completed), prescription_id),
            )
