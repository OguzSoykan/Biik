"""Anlamsal (embedding tabanlı) benzerlik yardımcıları — skorlamada sözcüksel
eşleşmenin ıskaladığı yakın terimleri yakalamak için.

similarity_fn(a, b) -> cosine ∈ [-1, 1]. deterministic._match_strength bunu
kullanır. Vektörler bir kez batch halinde embed edilip cache'lenir; similarity_fn
sadece sözlük araması + cosine yapar (çağrı başına API yok).
"""
from __future__ import annotations

import math
import re
from typing import Callable, Iterable

from src.openai_embedder import OpenAIEmbedder

_TURKISH_MAP = str.maketrans("şıöüçğŞİÖÜÇĞ", "sioucgSIOUCG")


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", str(text).translate(_TURKISH_MAP).lower()).strip()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


def build_similarity_fn(
    texts: Iterable[str],
    embedder: OpenAIEmbedder | None = None,
) -> Callable[[str, str], float] | None:
    """Verilen metinleri (benzersizleştirip) embed eder, bir similarity_fn döner.
    Metin yoksa None döner (skorlayıcı bu durumda salt sözcüksel çalışır)."""
    uniq = sorted({t.strip() for t in texts if t and t.strip()})
    if not uniq:
        return None

    embedder = embedder or OpenAIEmbedder()
    vectors = embedder.embed_texts(uniq)
    cache: dict[str, list[float]] = {_key(t): v for t, v in zip(uniq, vectors)}

    def similarity(a: str, b: str) -> float:
        va, vb = cache.get(_key(a)), cache.get(_key(b))
        if va is None or vb is None:
            return 0.0
        return _cosine(va, vb)

    return similarity
