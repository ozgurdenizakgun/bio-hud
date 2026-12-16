"""Daily care items from today's metrics against personal 7/30-day baselines.

General wellness guidance, not diagnosis. Texts are Turkish, like the dashboard.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import sqlite3
import threading
from datetime import date, datetime
from typing import Callable, Optional

import requests

from bio_hud.ai.tactical_commander import LLM_ERRORS, chat_completion
from bio_hud.config import AiConfig, AiSharing, AppearanceConfig, CareConfig
from bio_hud.storage.longitudinal_db import (
    ROUTINE_PRIORITY,
    LongitudinalDatabase,
    MetricSummary,
    Prescription,
    SessionSnapshot,
)

log = logging.getLogger(__name__)

HAIR = "Saç & Saç Derisi"
SKIN = "Göz Altı & Cilt"
POSTURE = "Göz & Duruş"
RECOVERY = "Toparlanma"
COSMETIC = (HAIR, SKIN)
DAILY_METRICS = ("bpm", "rmssd", "stress", "perclos", "blink_rate", "posture_score")

_ENRICH_PROMPT = (
    "Sen dikkatli bir kişisel bakım editörüsün. Sana JSON olarak günlük bakım maddeleri ve "
    "onları tetikleyen ölçümler verilir. Her maddenin 'details' metnini ölçümlere göre "
    "kişiselleştirip Türkçe, en çok 60 kelime olacak şekilde yeniden yaz. Ürün, ilaç, "
    "takviye, etken madde, doz veya teşhis EKLEME; var olan uyarıları ve hekime danışma notlarını koru. "
    'Yalnızca {"code": "yeni metin"} biçiminde tek bir JSON nesnesi döndür.'
)
_MAX_DETAILS_CHARS = 700


def _change(delta: float) -> str:
    return f"%{abs(delta):.0f} {'artış' if delta > 0 else 'düşüş'}"


class CareAdvisor:
    """Deterministic rules; the same summary always yields the same items."""

    def __init__(self, config: CareConfig, appearance: AppearanceConfig) -> None:
        self._config = config
        self._appearance = appearance

    def advise(
        self,
        summary: dict[str, MetricSummary],
        latest: SessionSnapshot,
        cosmetics: bool = False,
    ) -> list[Prescription]:
        """Posture, breaks and rest; with `cosmetics`, also "measure again" notes."""
        items = [
            *(self._hair(summary) + self._skin(summary) if cosmetics else ()),
            *self._eyes_and_posture(summary, latest),
            *self._recovery(summary),
        ]
        return sorted(items, key=lambda item: item.priority)

    def _delta(self, metric: MetricSummary, *, monthly_first: bool = False) -> Optional[float]:
        """Change against the preferred baseline, once today has enough samples."""
        if metric.samples < self._config.min_samples_today:
            return None
        order = (metric.delta_7d, metric.delta_30d)
        if monthly_first:
            order = order[::-1]
        return next((delta for delta in order if delta is not None), None)

    def _hair(self, summary: dict[str, MetricSummary]) -> list[Prescription]:
        config = self._config
        enough = config.min_samples_today
        ratio, density = summary["hairline_ratio"], summary["hair_density"]
        reasons = []
        if (
            ratio.samples >= enough
            and ratio.delta_30d is not None
            and ratio.delta_30d > config.hairline_tolerance_pct
        ):
            reasons.append(f"saç çizgisi ölçümünde {_change(ratio.delta_30d)}")
        if (
            density.samples >= enough
            and density.delta_30d is not None
            and density.delta_30d < -config.hair_density_drop_pct
        ):
            reasons.append(f"saç yoğunluğu ölçümünde {_change(density.delta_30d)}")
        if not reasons:
            return []
        return [
            Prescription(
                "hair_check",
                HAIR,
                "Saç ölçümünü tekrarla",
                f"30 günlük ortalamana göre {' ve '.join(reasons)}. Bu tek başına saç dökülmesi "
                "demek değildir; saç şekli, ışık ve kamera açısı da sonucu değiştirir. Birkaç gün "
                "aynı ışıkta ve aynı saç şekliyle tekrar ölç. Aynada da fark görüyorsan nedenini "
                "bir dermatoloğa sor.",
                3,
            )
        ]

    def _skin(self, summary: dict[str, MetricSummary]) -> list[Prescription]:
        config = self._config
        contrast = summary["undereye_darkness"]
        # Lighter than the cheek is not a dark circle, whatever the trend.
        darkness = self._delta(contrast) if (contrast.average or 0.0) > 0.0 else None
        changes = (
            (
                "göz altı şişliğinde",
                self._delta(summary["undereye_puffiness"]),
                config.undereye_tolerance_pct,
            ),
            ("göz altı koyuluğunda", darkness, config.undereye_tolerance_pct),
            ("kızarıklıkta", self._delta(summary["skin_redness"]), config.redness_tolerance_pct),
            ("cilt pürüzünde", self._delta(summary["skin_texture"]), config.texture_tolerance_pct),
        )
        reasons = [
            f"{name} {_change(delta)}"
            for name, delta, tolerance in changes
            if delta is not None and delta > tolerance
        ]
        if not reasons:
            return []
        return [
            Prescription(
                "skin_check",
                SKIN,
                "Cilt ölçümünü tekrarla",
                f"Kişisel ortalamana göre {', '.join(reasons)}. Işık, makyaj, uykusuzluk ve kamera "
                "ayarı bunu tek başına yapabilir. Yarın aynı ışıkta, makyajsız tekrar bak. Yanma, "
                "döküntü veya geçmeyen bir değişiklik varsa dermatoloğa danış.",
                3,
            )
        ]

    def _eyes_and_posture(
        self, summary: dict[str, MetricSummary], latest: SessionSnapshot
    ) -> list[Prescription]:
        config = self._config
        items = []
        perclos, posture = summary["perclos"], summary["posture_score"]
        blinks = summary["blink_rate"]
        rarely = (
            blinks.average is not None
            and blinks.samples >= config.min_samples_today
            and blinks.average < config.low_blink_rate
        )
        spike = self._delta(perclos)
        limit = self._appearance.perclos_threshold
        tired = max(perclos.average or 0.0, latest.perclos or 0.0)
        if tired >= limit or (spike is not None and spike > config.perclos_spike_pct):
            items.append(
                Prescription(
                    "eye_strain",
                    POSTURE,
                    "Göz molası: 20-20-20",
                    f"Gözlerin zamanın %{100 * tired:.0f} kadarında kapalıydı (uyarı sınırı "
                    f"%{100 * limit:.0f}); yorgun olabilirsin. Her 20 dakikada "
                    "20 saniye, 6 metre uzağa bak ve bilinçli göz kırp. Kuruluk veya "
                    "yanma sürerse göz hekimine danış. Uykun varsa araç kullanma, ara ver.",
                    1,
                )
            )
        elif rarely:
            items.append(
                Prescription(
                    "eye_blink",
                    POSTURE,
                    "Daha sık göz kırp",
                    f"Dakikada ortalama {blinks.average:.0f} kez kırpıyorsun; ekrana dalınca azalır "
                    "ve göz kurur. Saat başı 10 kez yavaşça kırp, her 20 dakikada 20 saniye uzağa "
                    "bak. Kuruluk sürerse göz hekimine danış.",
                    2,
                )
            )
        else:
            items.append(
                Prescription(
                    "eye_daily",
                    POSTURE,
                    "20-20-20 kuralını sürdür",
                    "Göz yorgunluğu eşiğin altında. Her 20 dakikada 20 saniye, 6 metre uzağa bak.",
                    ROUTINE_PRIORITY,
                )
            )

        scores = [s for s in (posture.average, latest.posture_score) if s is not None]
        if scores and min(scores) < config.posture_score_floor:
            items.append(
                Prescription(
                    "posture",
                    POSTURE,
                    "Ekran yüksekliğini ve oturuşu düzelt",
                    f"Duruş skoru {min(scores):.0f}/100. Ekranın üst kenarını göz hizasına, "
                    "ekranı bir kol boyu uzağa al; sırtını destekle. Her 45 dakikada kalk, "
                    "omuzlarını geriye çevir ve çeneni 10 kez nazikçe içeri çek.",
                    1,
                )
            )
        return items

    def _recovery(self, summary: dict[str, MetricSummary]) -> list[Prescription]:
        config = self._config
        stress = summary["stress"]
        rmssd, bpm = self._delta(summary["rmssd"]), self._delta(summary["bpm"])
        reasons = []
        if (
            stress.average is not None
            and stress.samples >= config.min_samples_today
            and stress.average >= config.stress_load
        ):
            reasons.append(f"nabız değişim skoru ortalama {stress.average:.0f}/100")
        if rmssd is not None and rmssd < -config.rmssd_drop_pct:
            reasons.append(f"HRV'de {_change(rmssd)}")
        if bpm is not None and bpm > config.bpm_rise_pct:
            reasons.append(f"nabızda {_change(bpm)}")
        if not reasons:
            return []
        return [
            Prescription(
                "recovery",
                RECOVERY,
                "Bugünü hafiflet",
                f"Bugün {', '.join(reasons)}. Hareket, kahve, uykusuzluk veya ışık da bunu yapabilir. "
                "İyi gelebilecekler: iki kez 5 dk yavaş nefes (4 sn al, 6 sn ver), 20 dk "
                "açık havada yürüyüş ve erken uyku. Göğüs ağrısı, "
                "bayılma hissi veya geçmeyen çarpıntıda sağlık kuruluşuna başvur.",
                1,
            )
        ]


def daily_payload(
    items: list[Prescription], summary: dict[str, MetricSummary]
) -> dict[str, object]:
    """What is sent to reword the day's items. Skin and hair data never is."""
    metrics = {}
    for name in DAILY_METRICS:
        metric = summary[name]
        if metric.average is not None:
            metrics[name] = {
                "today": round(metric.average, 3),
                "delta_7d_pct": metric.delta_7d and round(metric.delta_7d, 1),
                "delta_30d_pct": metric.delta_30d and round(metric.delta_30d, 1),
            }
    return {
        "items": [{"code": i.code, "title": i.title, "details": i.details} for i in items],
        "metrics": metrics,
    }


def parse_enrichment(reply: str, allowed: set[str]) -> dict[str, str]:
    """Accept only known codes with sane text; anything else keeps the offline text."""
    match = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    if match is None:
        raise ValueError("no JSON object in reply")
    data = json.loads(match.group(0))
    result = {}
    for code, text in data.items():
        if code in allowed and isinstance(text, str):
            cleaned = " ".join(text.split())
            if 20 <= len(cleaned) <= _MAX_DETAILS_CHARS:
                result[code] = cleaned
    return result


class CareService:
    """Stores snapshots and refreshes prescriptions on its own daemon thread.

    `on_updated` is invoked from that thread after the database changed.
    """

    def __init__(
        self,
        database: LongitudinalDatabase,
        advisor: CareAdvisor,
        ai: AiConfig,
        sharing: AiSharing,
        cosmetics: bool,
        on_updated: Callable[[], None],
    ) -> None:
        self._database = database
        self._advisor = advisor
        self._ai = ai
        # Replaced from the GUI thread; both values are immutable.
        self._sharing = sharing
        self._cosmetics = cosmetics
        self._on_updated = on_updated
        self._pending: queue.Queue[Optional[SessionSnapshot]] = queue.Queue()
        self._enriched: tuple[Optional[date], frozenset[str]] = (None, frozenset())
        self._thread = threading.Thread(target=self._run, name="care-service", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def configure(self, sharing: AiSharing, cosmetics: bool) -> None:
        self._sharing = sharing
        self._cosmetics = cosmetics

    def record(self, snapshot: SessionSnapshot) -> None:
        self._pending.put(snapshot)

    def stop(self, timeout: float = 2.0) -> None:
        """Finish queued writes; an LLM call in flight is abandoned."""
        self._pending.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout)

    def _run(self) -> None:
        with requests.Session() as session:
            while True:
                snapshot = self._pending.get()
                if snapshot is None:
                    return
                try:
                    self._handle(session, snapshot)
                except sqlite3.Error:
                    log.exception("Could not update the biometrics database")

    def _handle(self, session: requests.Session, snapshot: SessionSnapshot) -> None:
        day = datetime.fromtimestamp(snapshot.timestamp).date()
        self._database.add_snapshot(snapshot)
        summary = self._database.summary(day)
        items = self._advisor.advise(summary, snapshot, self._cosmetics)
        self._database.save_prescriptions(day, items)
        self._on_updated()

        if self._ai.api_key and self._sharing.daily and self._pending.empty():
            self._enrich(session, day, items, summary)

    def _enrich(
        self,
        session: requests.Session,
        day: date,
        items: list[Prescription],
        summary: dict[str, MetricSummary],
    ) -> None:
        """Ask once per day and rule, so costs stay bounded."""
        known_day, known = self._enriched
        if known_day != day:
            known = frozenset()
        fresh = [
            item
            for item in items
            if item.code not in known
            and item.priority < ROUTINE_PRIORITY
            and item.category not in COSMETIC
        ]
        if not fresh:
            return
        self._enriched = (day, known | {item.code for item in fresh})
        payload = daily_payload(fresh, summary)
        try:
            reply = chat_completion(
                session, self._ai, _ENRICH_PROMPT, json.dumps(payload, ensure_ascii=False)
            )
            details = parse_enrichment(reply, {item.code for item in fresh})
        except (*LLM_ERRORS, AttributeError) as exc:
            log.warning("Care enrichment skipped (%s: %s)", type(exc).__name__, exc)
            return
        if details:
            self._database.enrich_prescriptions(day, details)
            self._on_updated()
