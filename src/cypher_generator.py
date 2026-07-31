from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from src.config import get_chat_model
from src.labels import (
    ALL_NODE_LABELS,
    OPTIONAL_PROPS,
    REL_ENDPOINTS,
    REL_PROPS,
    REQUIRED_PROPS,
    SEVIYE_VALUES,
)

logger = logging.getLogger(__name__)

_DEFAULT_LIMIT = 50


# ---------------------------------------------------------------------------
# Şema metni — labels.py sabitlerinden OTOMATİK derlenir (elle yazılmaz)
# ---------------------------------------------------------------------------

def _build_schema_text() -> str:
    lines = ["## Node tipleri ve property'leri"]
    for label in sorted(ALL_NODE_LABELS):
        props = list(REQUIRED_PROPS.get(label, ())) + [
            f"{p}?" for p in OPTIONAL_PROPS.get(label, ())
        ]
        lines.append(f"- (:{label} {{id, {', '.join(props)}}})")

    lines.append("\n## İlişkiler (yönleri kesindir, ters kurma)")
    for rel_type, (src, tgt) in REL_ENDPOINTS.items():
        props = REL_PROPS.get(rel_type, ())
        prop_str = f" {{{', '.join(props)}}}" if props else ""
        lines.append(f"- (:{src})-[:{rel_type}{prop_str}]->(:{tgt})")

    lines.append(
        f"\nNotlar: SAHIP.seviye ∈ {sorted(SEVIYE_VALUES)}. "
        "id formatı: prefix_isim (ör. aday_jane_doe, skill_python, sirket_google). "
        "İsim eşleştirmede toLower(x.name) CONTAINS toLower('...') kullan — tam eşleşme kırılgandır."
    )
    return "\n".join(lines)


GRAPH_SCHEMA_TEXT = _build_schema_text()

_SYSTEM_PROMPT = f"""\
Sen bir Cypher sorgu üreticisisin. Aşağıdaki Memgraph şemasına göre, kullanıcının
Türkçe doğal dil sorgusunu TEK bir READ-ONLY Cypher sorgusuna çevir.

{GRAPH_SCHEMA_TEXT}

## Kurallar
- SADECE okuma: MATCH, OPTIONAL MATCH, WHERE, WITH, RETURN, ORDER BY, LIMIT, UNWIND, DISTINCT.
- CREATE, MERGE, DELETE, SET, REMOVE, DROP, CALL KESİNLİKLE YASAK.
- Sonuçta her zaman aday bilgisi döndür: aday.id AS aday_id, aday.name AS aday_name
  (soru başka bir şey saymıyorsa/istemiyorsa).
- embedding property'sini asla RETURN etme.
- Sorguya LIMIT ekle (max {_DEFAULT_LIMIT}).
- Yalnızca Cypher döndür — açıklama, markdown, yorum yazma.
- İsim/kurum/şirket/okul/sertifika eşleştirirken filtreye SADECE en ayırt edici
  tek kelimeyi koy (ör. "MEF Üniversitesi" → 'mef', "Google Inc." → 'google').
  "üniversite", "university", "mezunu", "şirket", "company", "sertifikası" gibi
  jenerik/ek kelimeleri filtreye KOYMA — eşleşmeyi kırarlar.
- Veriler İngilizce saklanmış olabilir (ör. kurum = "MEF University"); bu yüzden
  Türkçe ekleri değil, özel ismin çekirdek kelimesini kullan.

## Örnekler
Soru: "Python bilen adaylar"
MATCH (aday:Aday)-[:SAHIP]->(y:Yetenek)
WHERE toLower(y.name) CONTAINS 'python'
RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
LIMIT {_DEFAULT_LIMIT}

Soru: "AWS sertifikası olan ve Google'da çalışmış adaylar"
MATCH (aday:Aday)-[:TAMAMLADI]->(s:Sertifika)
WHERE toLower(s.name) CONTAINS 'aws'
MATCH (aday)-[:CALISTI]->(f:Sirket)
WHERE toLower(f.name) CONTAINS 'google'
RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
LIMIT {_DEFAULT_LIMIT}

Soru: "en çok yeteneği olan 5 aday"
MATCH (aday:Aday)-[:SAHIP]->(y:Yetenek)
RETURN aday.id AS aday_id, aday.name AS aday_name, count(y) AS yetenek_sayisi
ORDER BY yetenek_sayisi DESC
LIMIT 5

Soru: "MEF Üniversitesi mezunu adaylar"   (dikkat: sadece 'mef' ile eşleştir)
MATCH (aday:Aday)-[:MEZUN]->(e:Egitim)
WHERE toLower(e.kurum) CONTAINS 'mef'
RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
LIMIT {_DEFAULT_LIMIT}

Soru: "Mehmet adlı aday" / "Mehmet'in CV'si"
MATCH (aday:Aday)
WHERE toLower(aday.name) CONTAINS 'mehmet'
RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
LIMIT {_DEFAULT_LIMIT}

Soru: "doktor arıyorum"   (meslek soruları: meslek bir Yetenek DEĞİLDİR —
Egitim.derece ve CALISTI.rol alanlarında, İngilizce eş anlamlılarla ara)
MATCH (aday:Aday)-[:MEZUN]->(e:Egitim)
WHERE toLower(coalesce(e.derece, '')) CONTAINS 'medicine'
   OR toLower(coalesce(e.derece, '')) CONTAINS 'mbbs'
   OR toLower(coalesce(e.derece, '')) = 'md'
RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
UNION
MATCH (aday:Aday)-[c:CALISTI]->()
WHERE toLower(coalesce(c.rol, '')) CONTAINS 'physician'
   OR toLower(coalesce(c.rol, '')) CONTAINS 'doctor'
RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
LIMIT {_DEFAULT_LIMIT}
Aynı kalıbı diğer meslekler için de uygula (avukat→law/llb/attorney,
hemşire→nursing/nurse, öğretmen→education/teacher vb.).
"""

# ---------------------------------------------------------------------------
# Guard — üretilen Cypher'ın READ-ONLY olduğunu garanti eder
# ---------------------------------------------------------------------------

_FORBIDDEN_KEYWORDS = (
    "CREATE", "MERGE", "DELETE", "DETACH", "SET", "REMOVE", "DROP",
    "CALL", "LOAD", "FOREACH", "INDEX", "CONSTRAINT",
)


class CypherGuardError(ValueError):
    """Üretilen Cypher güvenlik kurallarını ihlal ediyor."""


def strip_markdown(text: str) -> str:
    """```cypher ... ``` bloklarını ve baştaki 'cypher' etiketini temizler."""
    text = text.strip()
    text = re.sub(r"^```(?:cypher)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip().rstrip(";").strip()


def guard_cypher(cypher: str, default_limit: int = _DEFAULT_LIMIT) -> str:
    """
    READ-ONLY doğrulaması yapar, LIMIT yoksa ekler.
    İhlalde CypherGuardError fırlatır. Temizlenmiş sorguyu döner.
    """
    cleaned = strip_markdown(cypher)
    if not cleaned:
        raise CypherGuardError("Boş Cypher sorgusu.")

    # String literal'ları çıkarıp keyword taraması yap (örn. name'de 'set' geçebilir)
    without_strings = re.sub(r"'[^']*'|\"[^\"]*\"", "''", cleaned)
    tokens = set(re.findall(r"[A-Za-z_]+", without_strings.upper()))

    forbidden = tokens.intersection(_FORBIDDEN_KEYWORDS)
    if forbidden:
        raise CypherGuardError(
            f"Yasaklı keyword içeriyor: {', '.join(sorted(forbidden))} — sadece okuma sorgusu üretilebilir."
        )

    first_word = re.match(r"\s*([A-Za-z]+)", cleaned)
    if not first_word or first_word.group(1).upper() not in ("MATCH", "OPTIONAL"):
        raise CypherGuardError("Sorgu MATCH ile başlamalı.")

    if "LIMIT" not in tokens:
        cleaned = f"{cleaned}\nLIMIT {default_limit}"

    return cleaned


# ---------------------------------------------------------------------------
# Sonuç sanitizasyonu
# ---------------------------------------------------------------------------

def _sanitize(value: Any) -> Any:
    """Row değerlerinden embedding alanlarını temizler (node dict'leri dahil)."""
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items() if k != "embedding"}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if hasattr(value, "items"):  # neo4j Node/Relationship
        return {k: _sanitize(v) for k, v in dict(value).items() if k != "embedding"}
    return value


def collect_aday_ids(rows: list[dict]) -> list[str]:
    """Row'lardan aday_ ile başlayan ID'leri toplar (sıra korunur, tekrarsız)."""
    seen: dict[str, None] = {}

    def visit(value: Any) -> None:
        if isinstance(value, str):
            if value.startswith("aday_"):
                seen.setdefault(value)
        elif isinstance(value, dict):
            for v in value.values():
                visit(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                visit(v)

    for row in rows:
        visit(row)
    return list(seen)


# ---------------------------------------------------------------------------
# Ana sınıf
# ---------------------------------------------------------------------------

@dataclass
class CypherResult:
    query: str
    cypher: str | None
    rows: list[dict] = field(default_factory=list)
    aday_ids: list[str] = field(default_factory=list)
    error: str | None = None
    attempts: int = 1

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "cypher": self.cypher,
            "rows": self.rows,
            "aday_ids": self.aday_ids,
            "error": self.error,
            "attempts": self.attempts,
        }


class CypherGenerator:
    """
    Text → Cypher → Result hattı:
    1. LLM sorguyu READ-ONLY Cypher'a çevirir (şema + few-shot).
    2. guard_cypher güvenlik doğrulaması yapar, LIMIT ekler.
    3. Memgraph'ta çalıştırılır; syntax hatasında hata mesajı LLM'e geri
       verilip 1 kez düzelttirilir (self-correction).
    """

    def __init__(self, model: str | None = None):
        self.model = model or get_chat_model()
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def _llm_cypher(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
        )
        return strip_markdown(response.choices[0].message.content or "")

    def run(self, query: str, driver) -> CypherResult:
        """Sorguyu çevirir ve verilen neo4j driver'ı üzerinde çalıştırır."""
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Soru: {query}"},
        ]

        cypher: str | None = None
        last_error: str | None = None

        for attempt in (1, 2):
            try:
                raw_cypher = self._llm_cypher(messages)
                cypher = guard_cypher(raw_cypher)
            except CypherGuardError as exc:
                last_error = str(exc)
                logger.warning("[TEXT2CYPHER] guard reddetti (deneme %d): %s", attempt, exc)
            except Exception as exc:
                last_error = f"LLM hatası: {exc}"
                logger.error("[TEXT2CYPHER] %s", last_error)
                break
            else:
                try:
                    with driver.session() as session:
                        result = session.run(cypher)
                        rows = [_sanitize(r.data()) for r in result]
                    aday_ids = collect_aday_ids(rows)
                    logger.info(
                        "[TEXT2CYPHER] query=%r cypher=%r rows=%d aday=%d deneme=%d",
                        query, cypher.replace("\n", " "), len(rows), len(aday_ids), attempt,
                    )
                    return CypherResult(
                        query=query, cypher=cypher, rows=rows,
                        aday_ids=aday_ids, attempts=attempt,
                    )
                except Exception as exc:
                    last_error = str(exc)
                    logger.warning(
                        "[TEXT2CYPHER] çalıştırma hatası (deneme %d): %s", attempt, exc
                    )

            if attempt == 1:
                # Self-correction: hatayı LLM'e geri ver
                messages.append({"role": "assistant", "content": cypher or "(üretilemedi)"})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Bu sorgu şu hatayı verdi:\n{last_error}\n\n"
                        "Hatayı düzelterek aynı soruya SADECE geçerli, read-only "
                        "Cypher sorgusu döndür."
                    ),
                })

        logger.error("[TEXT2CYPHER] başarısız: query=%r hata=%s", query, last_error)
        return CypherResult(
            query=query, cypher=cypher, rows=[], aday_ids=[],
            error=last_error, attempts=2,
        )
