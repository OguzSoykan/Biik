from __future__ import annotations

from src.labels import NODE_EGITIM, NODE_PROJE


def name_fallback_from_id(node_id: str) -> str:
    """'skill_machine_learning' → 'Machine Learning'"""
    return node_id.split("_", 1)[-1].replace("_", " ").title()


def embed_text_for(label: str, properties: dict, node_id: str = "") -> str:
    """
    Bir node'un embedding'e girecek metnini label bazlı üretir.
    Boş string dönerse node embed edilemez (çağıran taraf atlar).

    - Egitim  → "derece kurum" (Egitim'de name YOKTUR — derece/kurum vardır)
    - Proje   → "name aciklama"
    - diğerleri → name; name yoksa ID'den türetilir
    """
    props = properties or {}

    if label == NODE_EGITIM:
        parts = [str(props.get("derece") or ""), str(props.get("kurum") or "")]
        text = " ".join(p for p in parts if p.strip())
    elif label == NODE_PROJE:
        parts = [str(props.get("name") or ""), str(props.get("aciklama") or "")]
        text = " ".join(p for p in parts if p.strip())
    else:
        text = str(props.get("name") or "")

    text = text.strip()
    if not text and node_id:
        text = name_fallback_from_id(node_id)
    return text.strip()
