"""Everyday Turkish wording for every state the sensors can report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from bio_hud.config import Status
from bio_hud.context.focus_monitor import FatigueAlert
from bio_hud.context.typing_rhythm import TypingSummary
from bio_hud.dsp.rppg_engine import BiometricSnapshot
from bio_hud.vision.appearance_posture import AppearanceSnapshot

GOOD, WARN, BAD, IDLE = "good", "warn", "bad", "idle"

STATUS_NAMES: dict[Status, str] = {
    Status.NO_TARGET: "YÜZÜN GÖRÜNMÜYOR",
    Status.CALIBRATING: "TAKİPTEYİM",
    Status.OPTIMAL: "OLAĞAN",
    Status.ELEVATED: "YÜKSELDİ",
    Status.OVERLOAD: "ÇOK YÜKSELDİ",
}
_POSTURE_ISSUES: dict[str, str] = {
    "LEAN": "ekrana çok yakınsın",
    "SLOUCH": "aşağı kaymışsın",
    "HEAD DOWN": "başın öne düşmüş",
    "TILT": "başın yana eğik",
}


_REJECTIONS: dict[str, tuple[str, str]] = {
    "motion": ("çok hareket var", "Kıpırdayınca renk ölçümü bozulur. Birkaç saniye sabit dur."),
    "low_fps": ("kamera yavaş", "Kamera saniyede az kare veriyor. Işığı artır."),
    "weak": (
        "nabız sinyali zayıf",
        "Yüzüne önden, sabit bir ışık gelirse ve yaklaşırsan güçlenir.",
    ),
    "unconfirmed": ("ölçüm doğrulanıyor", "Aynı nabzı birkaç saniye üst üste görmem gerekiyor."),
    "conflict": (
        "ölçüm çelişkili",
        "İki hesap birbirinin iki katı çıktı; yanlış sayı göstermemek için atladım. Sabit dur.",
    ),
}


def status_name(snapshot: BiometricSnapshot) -> str:
    if snapshot.status is Status.CALIBRATING and snapshot.bpm is not None:
        return "NORMALİN ÖĞRENİLİYOR"
    return STATUS_NAMES[snapshot.status]


def ago(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f} sn önce"
    return f"{seconds / 60:.0f} dk önce"


def freshness(snapshot: BiometricSnapshot) -> str:
    """When the pulse on screen was really measured."""
    if snapshot.measured_at is None:
        return ""
    age = max(snapshot.timestamp - snapshot.measured_at, 0.0)
    if age < 1.5:
        return "Şimdi ölçüldü."
    return f"Son güvenilir ölçüm {age:.0f} sn önce."


@dataclass(frozen=True)
class Insight:
    """One card of the overview: what it is, how it is, and what to do."""

    title: str
    value: str
    level: str
    meaning: str


def signal_text(snapshot: BiometricSnapshot, min_confidence: float) -> str:
    if snapshot.status is Status.NO_TARGET:
        return ""
    if snapshot.status is Status.CALIBRATING and snapshot.bpm is not None:
        return f"sakin otur %{snapshot.baseline_progress * 100:.0f}"
    if snapshot.status is Status.CALIBRATING:
        if snapshot.calibration < 1.0:
            return f"hazırlanıyor %{snapshot.calibration * 100:.0f}"
        return "nabız sinyali zayıf"
    # A weak signal means the number on screen is the last reliable one.
    if snapshot.rejection or snapshot.confidence < min_confidence:
        return "sinyal zayıf, sabit dur"
    return "sinyal iyi"


def change_word(status: Status) -> str:
    """Follows the status, so word and colour always agree."""
    words = {Status.OPTIMAL: "düşük", Status.ELEVATED: "orta", Status.OVERLOAD: "yüksek"}
    return words.get(status, "")


def eye_text(appearance: AppearanceSnapshot) -> tuple[str, str]:
    """Return (short text, level)."""
    if appearance.eye_fatigue_high:
        return "yorgun, mola ver", WARN
    if appearance.low_blink:
        return "az kırpıyorsun", WARN
    if appearance.perclos is None:
        return ("ölçülüyor" if appearance.face_found else "bekliyor"), IDLE
    return "iyi", GOOD


def posture_text(appearance: AppearanceSnapshot) -> tuple[str, str]:
    if appearance.posture_alert:
        return _POSTURE_ISSUES.get(appearance.posture_issue, "bozuk"), WARN
    if appearance.face_found and not appearance.facing_screen:
        return "yana dönüksün", IDLE
    if appearance.posture_calibration < 1.0:
        if not appearance.face_found:
            return "bekliyor", IDLE
        return f"ayarlanıyor %{appearance.posture_calibration * 100:.0f}, dik otur", IDLE
    if appearance.posture_score is None:
        return "bekliyor", IDLE
    if appearance.posture_issue:
        return _POSTURE_ISSUES[appearance.posture_issue], IDLE
    return "iyi", GOOD


def insights(
    snapshot: BiometricSnapshot, appearance: AppearanceSnapshot, min_confidence: float
) -> list[Insight]:
    """Cards for pulse, pulse change, eyes, posture and measuring conditions, in that order."""
    return [
        _pulse(snapshot),
        _change(snapshot),
        _eyes(appearance),
        _posture(appearance),
        _conditions(snapshot, appearance, min_confidence),
    ]


def _pulse(snapshot: BiometricSnapshot) -> Insight:
    if snapshot.bpm is None:
        how = (
            "Sinyal güçlenince kendiliğinden gelir, beklemene gerek yok. Hızlandırmak için "
            "yüzüne önden ışık ver ve kameraya yaklaş."
        )
        if snapshot.last_bpm is not None:
            value = f"{snapshot.last_bpm:.0f} atım/dk ({ago(snapshot.last_age_s)})"
            return Insight("Nabız", value, IDLE, f"Son güvenilir ölçüm. {how}")
        return Insight("Nabız", "henüz okunamadı", IDLE, how)
    variability = ""
    if snapshot.rmssd is not None:
        variability = (
            f" Atımlar arası değişkenlik (HRV) yaklaşık {snapshot.rmssd:.0f} ms; "
            "dinlenmişken genelde yükselir."
        )
    if snapshot.bpm > 100:
        return Insight(
            "Nabız",
            f"{snapshot.bpm:.0f} atım/dk",
            WARN,
            "Otururken alışılmıştan hızlı. Hareket, kahve veya heyecan yapabilir; birkaç "
            "dakika dinlenip tekrar bak." + variability + f" {freshness(snapshot)}",
        )
    return Insight(
        "Nabız",
        f"{snapshot.bpm:.0f} atım/dk",
        GOOD,
        "Yetişkinlerde dinlenirken genelde 60-100 arasıdır; sporcularda daha düşük olabilir."
        + variability
        + f" {freshness(snapshot)}",
    )


def _change(snapshot: BiometricSnapshot) -> Insight:
    title = "Nabız değişimi"
    if snapshot.bpm is None:
        return Insight(title, "nabızla gelir", IDLE, "Gözler ve duruş nabız olmadan da çalışır.")
    if snapshot.stress is None:
        return Insight(
            title,
            f"normalin öğreniliyor %{snapshot.baseline_progress * 100:.0f}",
            IDLE,
            "15 saniyelik temiz sinyal gerekiyor; kıpırdayınca sayaç bekler. Sonraki ölçümler bu sakin haline göre "
            "karşılaştırılır.",
        )
    meaning = {
        Status.OPTIMAL: "Nabzın sakin haline yakın.",
        Status.ELEVATED: "Nabzın sakin halinin üstünde. Yavaşla, nefesini uzat.",
        Status.OVERLOAD: "Nabzın sakin halinin çok üstünde. Ara ver veya nefes molası başlat.",
    }[snapshot.status]
    level = {Status.OPTIMAL: GOOD, Status.ELEVATED: WARN}.get(snapshot.status, BAD)
    basis = f"Sakin nabzın {snapshot.baseline_bpm:.0f}"
    if snapshot.baseline_rmssd is None:
        basis += "; HRV için yeterli temiz ölçüm yok, yalnızca nabza bakılıyor"
    elif snapshot.rmssd is None:
        basis += "; HRV şu an yeterince temiz değil, yalnızca nabza bakılıyor"
    else:
        basis += f", sakin HRV'n {snapshot.baseline_rmssd:.0f} ms"
    return Insight(
        title,
        f"{change_word(snapshot.status)} ({snapshot.stress:.0f}/100)",
        level,
        f"{meaning} {basis}. Hareket, kahve ve ışık da etkiler; stres ölçümü değildir.",
    )


def _eyes(appearance: AppearanceSnapshot) -> Insight:
    _, level = eye_text(appearance)
    if appearance.eye_fatigue_high:
        closed = (appearance.perclos or 0.0) * 100
        return Insight(
            "Gözler",
            "yorgun",
            level,
            f"Son bir dakikanın %{closed:.0f} kadarında gözlerin kapalıydı; bu uyku veya yorgunluk "
            "işareti olabilir. Ara ver.",
        )
    if appearance.low_blink:
        return Insight(
            "Gözler",
            f"dakikada {appearance.blink_rate or 0:.0f} kırpma",
            level,
            "Ekrana dalınca göz kırpmayı unuturuz ve göz kurur. 10 kez yavaşça kırp, sonra "
            "20 saniye uzağa bak.",
        )
    if appearance.perclos is None:
        return Insight(
            "Gözler", "ölçülüyor", IDLE, "Ekrana dönükken yaklaşık 20 saniyede sonuç gelir."
        )
    meaning = "Yorgunluk belirtisi yok."
    # Until a full minute is observed, a low count proves nothing either way.
    if appearance.blink_rate is not None and appearance.blink_rate >= 8:
        meaning += f" Dakikada {appearance.blink_rate:.0f} kez kırpıyorsun."
    return Insight("Gözler", "iyi", level, meaning)


def _posture(appearance: AppearanceSnapshot) -> Insight:
    text, level = posture_text(appearance)
    if appearance.posture_alert:
        meaning = (
            "45 saniyeden uzun süredir böyle. Sırtını yasla, omuzlarını gevşet, ekranın üstünü "
            "göz hizasına getir."
        )
    elif appearance.face_found and not appearance.facing_screen:
        meaning = "Başın yana dönükken duruş ve göz ölçülmez. Ekrana dönünce devam eder."
    elif appearance.posture_calibration < 1.0:
        meaning = "Dik otur ve ekrana bak. Bu oturuşun senin doğru duruşun olarak kaydedilir."
    elif level == GOOD:
        meaning = "Kaydettiğin doğru duruşa yakınsın."
    else:
        meaning = (
            "Kısa süreli değişiklikler normaldir; uyarı 45 saniye sonra gelir. Yerini "
            "değiştirdiysen duruşunu yeniden ayarla."
        )
    return Insight("Duruş", text, level, meaning)


def _conditions(
    snapshot: BiometricSnapshot, appearance: AppearanceSnapshot, min_confidence: float
) -> Insight:
    title = "Ölçüm koşulları"
    if not appearance.face_found:
        return Insight(title, "yüz görünmüyor", WARN, "Kameranın karşısına geç.")
    if not appearance.lighting_stable:
        return Insight(
            title,
            "ışık değişiyor veya yetersiz",
            WARN,
            "Yüzüne önden, sabit bir ışık gelsin. Pencere veya masa lambası yeterli.",
        )
    if not appearance.facing_screen:
        return Insight(title, "yana dönüksün", WARN, "En iyi sonuç için kameraya düz bak.")
    if snapshot.rejection in _REJECTIONS and snapshot.calibration >= 1.0:
        value, advice = _REJECTIONS[snapshot.rejection]
        # Only movement and a slow camera are something the user did or can fix at once.
        level = WARN if snapshot.rejection in ("motion", "low_fps") else IDLE
        return Insight(title, value, level, f"{advice} {freshness(snapshot)}".rstrip())
    if snapshot.confidence < min_confidence:
        return Insight(
            title,
            "nabız sinyali zayıf",
            WARN,
            "Konuşmadan, kıpırdamadan biraz bekle. Ekrandaki nabız son güvenilir ölçümdür.",
        )
    return Insight(title, "iyi", GOOD, "Işık, açı ve nabız sinyali yeterli.")


def focus_insight(
    enabled: bool,
    flow: bool,
    focused_s: float,
    typing: TypingSummary,
    learned: bool,
    fatigue: Optional[FatigueAlert],
) -> Insight:
    title = "Odak"
    if not enabled:
        return Insight(
            title, "kapalı", IDLE, "Ayarlar'dan yazım ritmini açarsan akışta uyarılar susar."
        )
    if fatigue is not None:
        return Insight(title, "yorgunluk belirtisi", WARN, fatigue_text(fatigue, False))
    if flow:
        return Insight(
            title,
            "akıştasın",
            GOOD,
            "Göstergeyi küçülttüm; yalnızca nabzın çok yükselirse uyarırım.",
        )
    minutes = int(focused_s // 60)
    rhythm = (
        "Yazım normalin öğrenildi."
        if learned
        else "Yazım normalin öğreniliyor; yaklaşık yarım saatlik yazı gerekir."
    )
    errors = "" if typing.error_rate is None else f" Silme oranın %{typing.error_rate * 100:.0f}."
    return Insight(title, f"{minutes} dk aynı uygulamada", IDLE, f"{rhythm}{errors}")


def fatigue_text(alert: FatigueAlert, tactical: bool) -> str:
    rise = round(alert.error_rise_pct)
    if tactical:
        body = "HRV falling" if alert.hrv_dropped else "Pulse rising"
        return f"Error rate up {rise}%. {body}. Step away, ten minutes."
    body = "HRV'n düştü" if alert.hrv_dropped else "nabzın yükseldi"
    return f"Yazım hatan %{rise} arttı, {body}. 10 dakika ara ver."


_SPOKEN_POSTURE = {
    "LEAN": "Ekrana çok yaklaştın.",
    "SLOUCH": "Omuzlar çöktü.",
    "HEAD DOWN": "Başın öne düştü.",
    "TILT": "Başın yana eğildi.",
}


def spoken_posture(issue: str) -> str:
    return f"{_SPOKEN_POSTURE.get(issue, 'Duruşun bozuldu.')} Arkana yaslan ve üç derin nefes al."


def spoken_overload(snapshot: BiometricSnapshot, appearance: AppearanceSnapshot) -> str:
    """Names only what was really measured."""
    parts = ["Nabzın çok yükseldi."]
    if (
        snapshot.rmssd is not None
        and snapshot.baseline_rmssd is not None
        and snapshot.rmssd < 0.85 * snapshot.baseline_rmssd
    ):
        parts.append("HRV düştü.")
    if appearance.posture_alert:
        parts.append(_SPOKEN_POSTURE.get(appearance.posture_issue, ""))
    parts.append("Arkana yaslan ve üç derin nefes al.")
    return " ".join(part for part in parts if part)


def spoken_fatigue(alert: FatigueAlert) -> str:
    body = "HRV düştü" if alert.hrv_dropped else "nabzın yükseldi"
    return (
        f"Hata oranın yüzde {alert.error_rise_pct:.0f} arttı, {body}. "
        "Şu an zorlama. On dakika ekrandan kalk."
    )
