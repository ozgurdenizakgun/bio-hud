from __future__ import annotations

import dataclasses
import time

import pytest

from bio_hud.ai import care_advisor, tactical_commander
from bio_hud.ai.care_advisor import CareAdvisor, CareService, daily_payload
from bio_hud.ai.tactical_commander import TacticalCommander, Telemetry, live_payload
from bio_hud.config import (
    AiConfig,
    AiSharing,
    AppearanceConfig,
    CareConfig,
    Status,
    StorageConfig,
)
from bio_hud.storage.longitudinal_db import (
    METRICS,
    LongitudinalDatabase,
    MetricSummary,
    SessionSnapshot,
)

PRODUCTS = (
    "ketokonazol", "şampuan", "serum", "retinol", "niasinamid", "kafein + ", "hyaluronik",
    "ferritin", "b12", "vitamin", "takviye", "krem", "spf", "gözyaşı", "peptit", "biberiye",
)  # fmt: skip
TELEMETRY = Telemetry(
    Status.OPTIMAL, 72, 40, 10, "Mail", "Gizli konu", 3, "OTHER", posture_alert=True, request_id=7
)
ADVISOR = CareAdvisor(CareConfig(), AppearanceConfig())


def worst_day() -> dict[str, MetricSummary]:
    """Everything got much worse against both baselines."""
    summary = {name: MetricSummary(50.0, 20, 10.0, 10.0, 400.0, 400.0) for name in METRICS}
    for name in ("hair_density", "rmssd"):
        summary[name] = MetricSummary(10.0, 20, 50.0, 50.0, -80.0, -80.0)
    summary["perclos"] = MetricSummary(0.3, 20, 0.05, 0.05, 500.0, 500.0)
    return summary


def advice(summary=None, cosmetics=True):
    return ADVISOR.advise(summary or worst_day(), SessionSnapshot(time.time()), cosmetics)


def test_no_advice_names_a_product_or_test():
    low_blink = worst_day()
    low_blink["perclos"] = MetricSummary(0.01, 20)
    low_blink["blink_rate"] = MetricSummary(3.0, 20)
    for items in (advice(), advice(low_blink)):
        text = " ".join(f"{item.title} {item.details}" for item in items).lower()
        assert not [word for word in PRODUCTS if word in text]


def test_skin_and_hair_advice_needs_the_experimental_option():
    assert {"hair_check", "skin_check"} <= {item.code for item in advice()}
    hidden = [i for i in advice(cosmetics=False) if i.category in care_advisor.COSMETIC]
    assert hidden == []


def test_nothing_is_shared_by_default():
    assert live_payload(TELEMETRY, AiSharing()) == {}
    assert not any(dataclasses.astuple(AiSharing()))


@pytest.mark.parametrize(
    "group,keys",
    [
        ("vitals", {"status", "bpm", "rmssd", "pulse_change_score"}),
        ("body", {"posture_alert", "eye_fatigue_high", "low_blink", "break_due"}),
        ("app", {"active_app", "switch_rate"}),
        ("title", {"window_title"}),
    ],
)
def test_each_group_shares_only_its_own_fields(group, keys):
    assert set(live_payload(TELEMETRY, AiSharing(**{group: True}))) == keys


def test_daily_payload_leaves_out_skin_and_hair():
    metrics = daily_payload([], worst_day())["metrics"]
    assert not [name for name in metrics if "skin" in name or "hair" in name or "eye" in name]


@pytest.fixture
def requests_sent(monkeypatch):
    sent = []

    def fake(session, config, system, user):
        sent.append(user)
        return "Kısa bir öneri."

    monkeypatch.setattr(tactical_commander, "chat_completion", fake)
    monkeypatch.setattr(care_advisor, "chat_completion", fake)
    return sent


def ask(sharing: AiSharing):
    replies = []
    commander = TacticalCommander(AiConfig(api_key="test"), sharing, replies.append)
    commander.start()
    commander.request(TELEMETRY)
    deadline = time.time() + 3
    while not replies and time.time() < deadline:
        time.sleep(0.01)
    commander.stop()
    return replies[0]


def test_a_key_alone_sends_nothing(requests_sent):
    assert not ask(AiSharing(title=True, app=True)).from_llm
    assert requests_sent == []


def test_approved_request_omits_the_title_and_echoes_its_id(requests_sent):
    reply = ask(AiSharing(vitals=True, app=True))
    assert reply.from_llm
    assert reply.request_id == TELEMETRY.request_id
    assert "Gizli" not in requests_sent[0]


@pytest.mark.parametrize("daily", [False, True])
def test_daily_summary_is_sent_only_with_consent(tmp_path, requests_sent, daily):
    database = LongitudinalDatabase(StorageConfig(db_path=tmp_path / "test.db"))
    updates = []
    service = CareService(
        database, ADVISOR, AiConfig(api_key="test"), AiSharing(daily=daily), False,
        lambda: updates.append(1),
    )  # fmt: skip
    service.start()
    service.record(SessionSnapshot(time.time(), bpm=72, posture_score=20))
    deadline = time.time() + 3
    while not updates and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)
    service.stop()
    database.close()
    assert bool(requests_sent) is daily
