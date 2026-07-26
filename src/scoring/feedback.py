"""
Feedback tabanlı skor düzeltmesi (re-ranking beslemesi).

Benzer sorgularda verilmiş 👍/👎 geri bildirimleri, adayın deterministik
skorunu en fazla ±MAX_ADJUSTMENT puan oynatır. Saf fonksiyonlardır — DB
erişimi çağıran tarafın işidir (api/routes/feedback.py: fetch_feedbacks).
"""
from __future__ import annotations

import math
from typing import Any

# Sorgu benzerlik eşiği: yalnızca bu eşiğin üstündeki geçmiş sorguların
# feedback'i dikkate alınır
SIMILARITY_THRESHOLD = 0.85
# Skor düzeltmesinin mutlak üst sınırı (puan)
MAX_ADJUSTMENT = 5.0


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def feedback_adjustment(
    query_embedding: list[float],
    feedbacks: list[dict[str, Any]],
    threshold: float = SIMILARITY_THRESHOLD,
    max_adjustment: float = MAX_ADJUSTMENT,
) -> float:
    """
    Bir aday için skor düzeltmesi hesaplar.

    feedbacks: [{"verdict": "up"|"down", "query_embedding": [...]}]
    Sorgu benzerliği threshold'un altında kalan feedback'ler yok sayılır.
    Dönüş: [-max_adjustment, +max_adjustment] aralığında net değer.
    """
    net = 0
    for fb in feedbacks:
        emb = fb.get("query_embedding")
        if not emb:
            continue
        if cosine_similarity(query_embedding, emb) < threshold:
            continue
        verdict = fb.get("verdict")
        if verdict == "up":
            net += 1
        elif verdict == "down":
            net -= 1
    return max(-max_adjustment, min(max_adjustment, float(net)))


def apply_adjustment(scored: dict[str, Any], adjustment: float) -> dict[str, Any]:
    """Skoru [0, 100] içinde kalarak düzeltir, breakdown'a kaydeder."""
    if adjustment == 0:
        return scored
    original = scored.get("score", 0)
    scored["score"] = int(max(0, min(100, original + adjustment)))
    breakdown = scored.setdefault("breakdown", {})
    breakdown["feedback_adjustment"] = adjustment
    return scored
