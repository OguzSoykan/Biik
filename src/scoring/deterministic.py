"""
Deterministik aday skorlama çekirdeği.

Skor LLM tahmini DEĞİLDİR: aynı girdiyle her çağrıda aynı sonucu verir ve her
puanın gerekçesi graph kanıtlarına (evidence) dayanır. LLM yalnızca anlatı
(ozet/guclu_yonler/eksikler/oneri) üretir — bkz. src/candidate_scorer.py.

Girdi:
- Requirements: sorgudan çıkarılmış yapılandırılmış gereksinimler
  (QueryExpander.expand çıktısından requirements_from_expansion ile üretilir)
- candidate_context: GraphRetriever.get_candidate_context çıktısı
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Ağırlıklar — toplamı 1.0; uygulanamayan bileşenler çıkarılıp yeniden normalize edilir
# ---------------------------------------------------------------------------
WEIGHTS = {
    "skill_match": 0.40,
    "position_match": 0.25,
    "evidence_bonus": 0.15,
    "experience_match": 0.20,
}

# SAHIP.seviye çarpanları — seviye verisi yoksa nötr 0.75 varsayılır
SEVIYE_FACTOR = {"novice": 0.5, "intermediate": 0.75, "expert": 1.0}
_DEFAULT_SEVIYE_FACTOR = 0.75

# SAHIP dışı (proje/eğitim/sertifika ile kanıtlanan) skill'lere uygulanan indirim
_EVIDENCED_SKILL_FACTOR = 0.85

# Eşleşme güçleri
_EXACT = 1.0
_PARTIAL = 0.7          # substring / token kesişimi
# Anlamsal (embedding) eşleşme — cosine eşikleri kademeli güce çevrilir.
# text-embedding-3-large ölçümü (eval_scoring.py kalibrasyonu): TR<->EN yakın
# eş anlam ~0.49-0.57, alakasız ~0.16-0.29. Bu yüzden eşikler bu banda göre.
_SEMANTIC_TIERS = ((0.58, 0.85), (0.50, 0.65), (0.42, 0.5))

_TURKISH_MAP = str.maketrans("şıöüçğŞİÖÜÇĞ", "sioucgSIOUCG")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(text).translate(_TURKISH_MAP).lower()).strip()


def _match_strength(
    wanted: str,
    candidate: str,
    similarity_fn: Callable[[str, str], float] | None = None,
) -> float:
    """İki terim arasındaki eşleşme gücü: 1.0 tam, 0.7 kısmi, 0 yok."""
    w, c = _norm(wanted), _norm(candidate)
    if not w or not c:
        return 0.0
    if w == c:
        return _EXACT
    if w in c or c in w:
        return _PARTIAL
    # Token kesişimi: jenerik tek kelime ("Engineer") yetmesin — Jaccard ≥ 0.5
    w_tokens, c_tokens = set(w.split()), set(c.split())
    union = w_tokens | c_tokens
    if union and len(w_tokens & c_tokens) / len(union) >= 0.5:
        return _PARTIAL
    # Anlamsal eşleşme: cosine'i kademeli güce çevir (sözcüksel ıska için son çare)
    if similarity_fn is not None:
        sim = similarity_fn(wanted, candidate)
        for threshold, strength in _SEMANTIC_TIERS:
            if sim >= threshold:
                return strength
    return 0.0


# ---------------------------------------------------------------------------
# Gereksinim çıkarımı
# ---------------------------------------------------------------------------

@dataclass
class Requirements:
    raw_query: str
    skills: list[str] = field(default_factory=list)
    positions: list[str] = field(default_factory=list)
    min_years: float | None = None


def requirements_from_expansion(query: str, expansion: dict) -> Requirements:
    """
    QueryExpander.expand(query) çıktısını Requirements'a çevirir.
    Yıl kriteri sorgudan regex ile çıkarılır ("5 yıl", "en az 3 yıllık" vb.).
    """
    match = re.search(r"(\d+)\s*(?:\+\s*)?y[ıi]l", query.lower())
    min_years = float(match.group(1)) if match else None

    return Requirements(
        raw_query=query,
        skills=list(dict.fromkeys(expansion.get("core_skills") or [])),
        positions=list(dict.fromkeys(expansion.get("related_positions") or [])),
        min_years=min_years,
    )


# ---------------------------------------------------------------------------
# Alt skorlar
# ---------------------------------------------------------------------------

def _skill_evidence_map(ctx: dict) -> dict[str, list[str]]:
    """Aday bağlamındaki her skill adı için destekleyici kanıt satırları."""
    evidence: dict[str, list[str]] = {}

    def add(skill_name: str, line: str) -> None:
        evidence.setdefault(_norm(skill_name), []).append(line)

    for p in ctx.get("projects") or []:
        for s in p.get("used_skills") or []:
            add(s, f"KULLANDI({p.get('id') or p.get('name')})")
    for c in ctx.get("certificates") or []:
        for s in c.get("proven_skills") or []:
            add(s, f"SERTIFIKA_KANITLAR({c.get('id') or c.get('name')})")
    for e in ctx.get("education") or []:
        for s in e.get("learned_skills") or []:
            add(s, f"EGITIM_KAZANDIRDI({e.get('id') or e.get('derece')})")
    return evidence


def _score_skills(
    req: Requirements,
    ctx: dict,
    similarity_fn: Callable[[str, str], float] | None,
) -> tuple[float | None, float | None, list[str]]:
    """
    Döner: (skill_match, evidence_bonus, evidence_satırları)
    Gereksinimde skill yoksa (None, None, []) — bileşen uygulanamaz.
    """
    if not req.skills:
        return None, None, []

    cand_skills = ctx.get("skills") or []
    evidence_map = _skill_evidence_map(ctx)

    contributions: list[float] = []
    supported = 0
    matched = 0
    evidence_lines: list[str] = []

    for wanted in req.skills:
        best: tuple[float, dict | None] = (0.0, None)
        for cs in cand_skills:
            strength = _match_strength(wanted, cs.get("name") or "", similarity_fn)
            if strength > best[0]:
                best = (strength, cs)

        strength, cs = best
        if strength == 0.0 or cs is None:
            contributions.append(0.0)
            continue

        matched += 1
        seviye = cs.get("seviye")
        factor = SEVIYE_FACTOR.get(seviye, _DEFAULT_SEVIYE_FACTOR)
        sure_yil = cs.get("sure_yil")
        try:
            yil_factor = min(1.0, 0.7 + 0.1 * float(sure_yil)) if sure_yil else 1.0
        except (TypeError, ValueError):
            yil_factor = 1.0
        # Doğrudan beyan edilen (SAHIP) skill, dolaylı kanıtlanandan (proje/eğitim/
        # sertifika) daha güçlü bir iddiadır — dolaylıları hafifçe indir.
        source_factor = _EVIDENCED_SKILL_FACTOR if cs.get("source") else 1.0
        contributions.append(strength * factor * yil_factor * source_factor)

        source = cs.get("source")
        parts = [source.upper()] if source else [f"SAHIP({seviye or 'seviye?'})"]
        supports = evidence_map.get(_norm(cs.get("name") or ""), [])
        if supports:
            supported += 1
            parts.extend(supports)
        evidence_lines.append(f"{cs.get('name')}: {' + '.join(parts)}")

    # Sorgu genişletmesi 10 teğet skill üretir; adayı SAHİP OLMADIĞI teğet
    # skill'ler için cezalandırmak (mean-over-all) gerçek eşleşmeleri ~0'a çeker.
    # Bunun yerine: eşleşen skill'lerin ortalaması × hafif kapsam bonusu.
    # Hiç eşleşme yoksa 0 (distractor'lar düşük kalır).
    positive = [c for c in contributions if c > 0]
    if positive:
        mean_positive = sum(positive) / len(positive)
        coverage = 0.7 + 0.3 * min(1.0, len(positive) / 3.0)
        skill_match = min(1.0, mean_positive * coverage)
    else:
        skill_match = 0.0
    evidence_bonus = (supported / matched) if matched else 0.0
    return skill_match, evidence_bonus, evidence_lines


def _score_positions(
    req: Requirements,
    ctx: dict,
    similarity_fn: Callable[[str, str], float] | None,
) -> tuple[float | None, list[str]]:
    if not req.positions:
        return None, []

    cand_positions = ctx.get("positions") or []
    evidence_lines: list[str] = []
    scores: list[float] = []
    for wanted in req.positions:
        best: tuple[float, dict | None] = (0.0, None)
        for cp in cand_positions:
            strength = _match_strength(wanted, cp.get("name") or "", similarity_fn)
            if strength > best[0]:
                best = (strength, cp)
        scores.append(best[0])
        if best[1] is not None:
            evidence_lines.append(f"{best[1].get('name')}: POZISYONUNDA (aranan: {wanted})")

    return max(scores) if scores else 0.0, evidence_lines


_YEAR_RE = re.compile(r"(19|20)\d{2}")


def _total_experience_years(ctx: dict) -> float | None:
    """CALISTI baslangic/bitis yıllarından toplam deneyim. Hesaplanamazsa None.

    Örtüşen dönemler BİRLEŞTİRİLİR: aynı yıllarda birden çok pozisyon/şirket
    olan adayda süreler toplanmaz (aksi hâlde "147 yıl deneyim" gibi absürt
    sonuçlar çıkıyor). Takvimde gerçekten çalışılmış yıl sayısı döner.
    """
    current_year = datetime.now().year
    intervals: list[tuple[int, int]] = []
    for c in ctx.get("companies") or []:
        start_m = _YEAR_RE.search(str(c.get("baslangic") or ""))
        if not start_m:
            continue
        start = int(start_m.group(0))
        end_m = _YEAR_RE.search(str(c.get("bitis") or ""))
        end = int(end_m.group(0)) if end_m else current_year
        end = min(end, current_year)  # gelecekteki bitiş tarihlerini bugüne kırp
        if end >= start:
            intervals.append((start, end))
    if not intervals:
        return None

    intervals.sort()
    total = 0
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:            # örtüşüyor veya bitişik → birleştir
            cur_end = max(cur_end, end)
        else:                           # kopuk dönem → öncekini say, yeniye geç
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return float(total)


def _score_experience(req: Requirements, ctx: dict) -> tuple[float | None, list[str]]:
    """Döner: (experience_match | None, unverified notları)"""
    if req.min_years is None:
        return None, []

    total = _total_experience_years(ctx)
    if total is None:
        # Veri yok → cezalandırma YOK, bileşen ağırlıktan düşer, not eklenir
        return None, [
            f"Minimum {req.min_years:.0f} yıl deneyim kriteri CV'de doğrulanamadı"
        ]
    return min(1.0, total / req.min_years), []


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def score_candidate(
    req: Requirements,
    ctx: dict[str, Any],
    similarity_fn: Callable[[str, str], float] | None = None,
) -> dict[str, Any]:
    """
    Deterministik skor: {score: 0-100, breakdown, evidence, unverified}

    Uygulanamayan bileşenler (ör. sorguda yıl kriteri yok) ağırlıktan düşülür
    ve kalan ağırlıklar yeniden normalize edilir.
    """
    skill_match, evidence_bonus, skill_evidence = _score_skills(req, ctx, similarity_fn)
    position_match, position_evidence = _score_positions(req, ctx, similarity_fn)
    experience_match, unverified = _score_experience(req, ctx)

    components: dict[str, float | None] = {
        "skill_match": skill_match,
        "position_match": position_match,
        "evidence_bonus": evidence_bonus,
        "experience_match": experience_match,
    }

    applicable = {k: v for k, v in components.items() if v is not None}
    if applicable:
        total_weight = sum(WEIGHTS[k] for k in applicable)
        raw = sum(WEIGHTS[k] * v for k, v in applicable.items()) / total_weight
    else:
        raw = 0.0

    return {
        "score": round(raw * 100),
        "breakdown": {
            k: (round(v, 3) if v is not None else None) for k, v in components.items()
        },
        "evidence": skill_evidence + position_evidence,
        "unverified": unverified,
    }
