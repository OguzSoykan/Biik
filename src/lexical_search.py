"""Kelime tabanlı (lexical) aday arama — vektör aramasının yanında İKİNCİ kaynak.

Neden gerekli: embedding araması kısa ve ayırt edici teknik terimlerde
güvenilir değildir. "SAP", "C++", "Kubernetes" gibi terimler anlamsal uzayda
çok sayıda komşuya yakın durur ve doğru aday listeye hiç girmeyebilir. Kelime
eşleşmesi bu tür terimlerde birebir garanti verir.

Bilinçli kapsam: yalnızca `Yetenek` ve `Pozisyon` isimleri. Şirket ve sertifika
adları da eklenebilirdi ama sorguyla rastgele örtüşme (gürültü) riski yüksek.

Bu modül vektör havuzuyla BİRLEŞTİRME yapmaz — kendi sıralı listesini döner.
Birleştirme ve kaynak etiketleme çağıran tarafın (agent/tools.py) işidir; böylece
hangi adayın hangi kaynaktan geldiği ölçülebilir kalır.
"""
from __future__ import annotations

import re
from typing import Any

# Bir aday, eşleşen ayrı anahtar terim sayısına göre puanlanır. Aynı terimin
# birden çok node'da geçmesi tek sayılır (kanıt çeşitliliği > tekrar).
_EXACT_WEIGHT = 1.0     # terim, node adının tamamına eşit  ("Python" == "Python")
_PARTIAL_WEIGHT = 0.6   # terim, node adının içinde geçiyor ("Python" ⊂ "Python 3.12")

# Yetenek ve Pozisyon adlarında terim arar; hangi terimin hangi node'da
# eşleştiğini ve eşleşmenin tam mı kısmi mi olduğunu döner.
_LEXICAL_QUERY = """
UNWIND $terms AS term
MATCH (aday:Aday)-[:SAHIP]->(y:Yetenek)
WHERE toLower(coalesce(y.name, '')) CONTAINS term
RETURN term AS term, aday.id AS aday_id,
       coalesce(aday.name, aday.id) AS name,
       toLower(y.name) AS matched, 'Yetenek' AS label
UNION
UNWIND $terms AS term
MATCH (aday:Aday)-[:PROJEDE_YER_ALDI]->(:Proje)-[:KULLANDI]->(y:Yetenek)
WHERE toLower(coalesce(y.name, '')) CONTAINS term
RETURN term AS term, aday.id AS aday_id,
       coalesce(aday.name, aday.id) AS name,
       toLower(y.name) AS matched, 'Yetenek' AS label
UNION
UNWIND $terms AS term
MATCH (aday:Aday)-[:POZISYONUNDA]->(p:Pozisyon)
WHERE toLower(coalesce(p.name, '')) CONTAINS term
RETURN term AS term, aday.id AS aday_id,
       coalesce(aday.name, aday.id) AS name,
       toLower(p.name) AS matched, 'Pozisyon' AS label
"""

# Bu kelimeler tek başına aranmaz: her CV'de geçer, ayırt etmez.
_STOPWORDS = {
    "experience", "experienced", "skill", "skills", "knowledge", "senior", "junior",
    "developer", "engineer", "specialist", "expert", "years", "year", "good",
    "strong", "deneyim", "deneyimi", "bilgi", "bilgisi", "kidemli", "kıdemli",
}

_MIN_TERM_LEN = 2  # "C" gibi tek harfli terimler her yere eşleşir, alınmaz


def word_match(term: str, name: str) -> bool:
    """Terim, `name` içinde TAM KELİME olarak geçiyor mu?

    Cypher tarafında `CONTAINS` kullanıyoruz (hızlı ve dialect-bağımsız), ama
    salt substring kısa terimlerde saçmalıyor — ölçülen gerçek örnekler:
      'api' ⊂ "Venture Capital", "Group therapies"
      'git' ⊂ "Digital illustration"
      'aws' ⊂ "Driving laws", "chop saws"
    Bu yüzden DB'den dönen her eşleşme burada kelime sınırıyla doğrulanır.

    `\\b` kullanılmıyor: "C++", "C#", ".NET" gibi terimlerin uçları kelime
    karakteri olmadığı için `\\b` yanlış davranır. Yerine terimin iki yanında
    alfanümerik karakter OLMAMASI aranır — ve bu kontrol yalnızca terimin
    ALFANÜMERİK olan uçlarına uygulanır. Aksi hâlde ".net" ↔ "ASP.NET"
    eşleşmesi kaçardı (nokta zaten kendisi bir sınır işaretidir).
    """
    raw = term.strip().lower()
    if not raw:
        return False
    t = re.escape(raw)
    prefix = r"(?<![a-z0-9])" if raw[0].isalnum() else ""
    suffix = r"(?![a-z0-9])" if raw[-1].isalnum() else ""
    return re.search(prefix + t + suffix, name.lower()) is not None


def normalize_terms(keywords: list[str]) -> list[str]:
    """Anahtar terimleri aramaya hazır hâle getirir: küçük harf, tekilleştirme,
    jenerik ve çok kısa terimlerin atılması."""
    out: list[str] = []
    for kw in keywords or []:
        t = re.sub(r"\s+", " ", str(kw or "")).strip().lower()
        if len(t) < _MIN_TERM_LEN or t in _STOPWORDS:
            continue
        if t not in out:
            out.append(t)
    return out


def lexical_search_candidates(
    keywords: list[str],
    session,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Anahtar terimlerle aday arar, eşleşen ayrı terim sayısına göre sıralar.

    Döner: [{id, name, lexical_score, matched_terms}] — en iyi `limit` aday.
    """
    terms = normalize_terms(keywords)
    if not terms:
        return []

    rows = session.run(_LEXICAL_QUERY, terms=terms).data()

    agg: dict[str, dict[str, Any]] = {}
    for r in rows:
        aid = r.get("aday_id")
        term = r.get("term")
        if not aid or not term:
            continue
        matched_name = r.get("matched") or ""
        # Substring gürültüsünü ele: terim tam kelime olarak geçmiyorsa sayma
        if not word_match(term, matched_name):
            continue
        weight = _EXACT_WEIGHT if matched_name.strip() == term else _PARTIAL_WEIGHT

        entry = agg.setdefault(
            aid, {"id": aid, "name": r["name"], "lexical_score": 0.0, "_terms": {}}
        )
        # Aynı terim için en iyi eşleşme türü tutulur (tam > kısmi)
        if weight > entry["_terms"].get(term, 0.0):
            entry["_terms"][term] = weight

    results = []
    for entry in agg.values():
        entry["lexical_score"] = round(sum(entry["_terms"].values()), 3)
        entry["matched_terms"] = sorted(entry.pop("_terms").keys())
        results.append(entry)

    # Çok terim eşleşeni öne al; eşitlikte adı sabit tut (deterministik sıra)
    results.sort(key=lambda x: (-x["lexical_score"], x["id"]))
    return results[:limit]
