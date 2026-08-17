from __future__ import annotations

import os
from typing import Any

from langchain_core.tools import tool
from neo4j import GraphDatabase

from src.candidate_scorer import CandidateScorer
from src.cypher_generator import CypherGenerator
from src.graph_retriever import GraphRetriever
from src.query_expander import QueryExpander
from src.vector_search import embed_query, multi_label_vector_search

_DEFAULT_URI = "bolt://localhost:7687"

_expander: QueryExpander | None = None
_scorer: CandidateScorer | None = None
_cypher_gen: CypherGenerator | None = None


def _get_cypher_generator() -> CypherGenerator:
    global _cypher_gen
    if _cypher_gen is None:
        _cypher_gen = CypherGenerator()
    return _cypher_gen


def _get_expander() -> QueryExpander:
    global _expander
    if _expander is None:
        _expander = QueryExpander()
    return _expander


def _get_scorer() -> CandidateScorer:
    global _scorer
    if _scorer is None:
        _scorer = CandidateScorer()
    return _scorer


def _get_driver():
    uri = os.getenv("MEMGRAPH_URI", _DEFAULT_URI)
    user = os.getenv("MEMGRAPH_USER", "")
    password = os.getenv("MEMGRAPH_PASSWORD", "")
    auth = (user, password) if user else None
    return GraphDatabase.driver(uri, auth=auth)


# Vector hit'lerinden adaya giden YÖNLÜ, ilgili yollar (yönsüz *1..2 yerine):
# doğrudan aday->hit ilişkileri + projede kullanılan beceriler (aday->proje->skill).
_RANK_QUERY = """
UNWIND $ids AS hid
MATCH (aday:Aday)-[:SAHIP|CALISTI|MEZUN|POZISYONUNDA|TAMAMLADI|PROJEDE_YER_ALDI]->(n {id: hid})
RETURN hid AS hit_id, aday.id AS aday_id, coalesce(aday.name, aday.id) AS name
UNION
UNWIND $ids AS hid
MATCH (aday:Aday)-[:PROJEDE_YER_ALDI]->(:Proje)-[:KULLANDI]->(n {id: hid})
RETURN hid AS hit_id, aday.id AS aday_id, coalesce(aday.name, aday.id) AS name
"""

_POOL_PER_LABEL = 25   # her label'dan çekilen hit sayısı (havuz)
_CANDIDATE_LIMIT = 20  # LLM'e giden, alakaya göre sıralı aday sayısı


# Bu mesafenin üstündeki hit'ler alaka hesabına GİRMEZ. Gözlem (text-embedding-
# 3-large, cosine distance): gerçek eşleşmeler ~0.3-1.0, jenerik/alakasız
# düğümler ("Problem çözme", "İletişim becerileri") ~1.1+.
_MAX_HIT_DISTANCE = 1.05


def _relevance_ranked_candidates(session, hits, limit=_CANDIDATE_LIMIT):
    """Adayları vektör alakasına göre sıralar (keyfi LIMIT yerine).

    Her adayın skoru: bağlı olduğu hit düğümlerinin yakınlık ağırlıklarının
    toplamı — böylece hem GÜÇLÜ eşleşen hem de BİRDEN ÇOK kritere değen adaylar
    öne çıkar. En iyi `limit` aday döner.

    İki koruma (aksi hâlde 10+ jenerik zayıf hit'i olan alakasız aday, 3 güçlü
    hit'i olan gerçek adayı geçebiliyordu):
    - _MAX_HIT_DISTANCE üstü hit'ler tamamen atılır.
    - Ağırlık küpe yükseltilir: zayıf hit'in katkısı güçlünün katbekat altında
      kalır (0.3 mesafe → 0.46, 1.0 mesafe → 0.13). Nitelik > nicelik.
    """
    weight = {
        h["id"]: (1.0 / (1.0 + max(0.0, float(h["score"])))) ** 3
        for h in hits
        if float(h["score"]) <= _MAX_HIT_DISTANCE
    }
    if not weight:
        return []
    rows = session.run(_RANK_QUERY, ids=list(weight.keys())).data()

    agg: dict[str, dict] = {}
    for r in rows:
        aid = r.get("aday_id")
        if not aid:
            continue
        entry = agg.setdefault(aid, {"id": aid, "name": r["name"], "relevance": 0.0})
        entry["relevance"] += weight.get(r["hit_id"], 0.0)

    ranked = sorted(agg.values(), key=lambda x: x["relevance"], reverse=True)
    for r in ranked:
        r["relevance"] = round(r["relevance"], 3)
    return ranked[:limit]


@tool
def expand_query(query: str) -> dict:
    """
    Kullanıcı sorgusunu ilgili teknik terimler ve pozisyonlarla genişletir.
    Sorgu çok kısa veya belirsizse önce bu tool çağrılmalıdır.
    """
    return _get_expander().expand(query)


def _multi_term_hits(query: str, driver, top_k: int) -> list[dict[str, Any]]:
    """Sorguyu VE genişletilmiş eş anlamlılarını AYRI AYRI embed edip arar,
    hit'leri birleştirir (aynı node için en iyi mesafe tutulur).

    Neden: tek embedding çok anlamlı kelimelerde yanlış kümeye yapışabiliyor —
    ör. "doktor" → "doctorate/PhD" node'ları. "physician, MBBS" gibi eş
    anlamlılar ayrı aranınca doğru node'lar da havuza girer.
    """
    terms = [query]
    try:
        exp = _get_expander().expand(query)
        extra = (exp.get("expanded_terms") or []) + (exp.get("related_positions") or [])
        terms += [t for t in extra if t and t.strip()][:5]
    except Exception:
        pass

    best: dict[str, dict[str, Any]] = {}
    for term in dict.fromkeys(terms):
        try:
            vec = embed_query(term)
            for h in multi_label_vector_search(vec, top_k_per_label=top_k, driver=driver):
                cur = best.get(h["id"])
                if cur is None or h["score"] < cur["score"]:
                    best[h["id"]] = h
        except Exception as e:
            print(f"  [WARN] '{term}' araması atlandı: {e}")
    return sorted(best.values(), key=lambda x: x["score"])


@tool
def vector_search_candidates(query: str, top_k: int = _POOL_PER_LABEL) -> dict[str, Any]:
    """
    Sorguyu VE eş anlamlılarını embedding'e çevirir, Memgraph vector
    index'lerinde benzer node'ları bulur ve adayları VEKTÖR ALAKASINA göre
    sıralayıp döner. En alakalı adaylar listenin başındadır.
    """
    driver = _get_driver()
    try:
        hits = _multi_term_hits(query, driver, top_k)
        with driver.session() as session:
            candidates = _relevance_ranked_candidates(session, hits)
        return {"hits": hits[:10], "candidates": candidates}
    finally:
        driver.close()


@tool
def get_candidate_profile(aday_id: str) -> dict[str, Any] | None:
    """
    Belirli bir adayın tam profilini Memgraph'tan çeker.
    Beceriler, pozisyonlar, şirketler, eğitim, sertifikalar ve projeler dahil.
    """
    driver = _get_driver()
    try:
        with GraphRetriever(driver=driver) as retriever:
            return retriever.get_candidate_context(aday_id)
    finally:
        driver.close()


@tool
def score_candidate(query: str, aday_id: str) -> dict[str, Any]:
    """
    Belirli bir adayı iş gereksinimlerine göre LLM ile puanlar (0-100).
    Güçlü yönler, eksikler ve öneri döner.
    """
    driver = _get_driver()
    try:
        with GraphRetriever(driver=driver) as retriever:
            ctx = retriever.get_candidate_context(aday_id)
    finally:
        driver.close()

    if not ctx:
        return {"error": f"Aday bulunamadı: {aday_id}"}
    return _get_scorer().score(query, ctx)


@tool
def rank_candidates(query: str, aday_ids: list[str]) -> list[dict[str, Any]]:
    """
    Verilen aday listesini deterministik skor + LLM anlatısıyla sıralar.
    En uygun adaylar başta gelecek şekilde puanlı liste döner.
    """
    driver = _get_driver()
    try:
        with GraphRetriever(driver=driver) as retriever:
            contexts = [
                ctx for aday_id in aday_ids
                if (ctx := retriever.get_candidate_context(aday_id))
            ]
        return _get_scorer().score_many(query, contexts)
    finally:
        driver.close()


@tool
def hyde_search(query: str, top_k: int = 20) -> list[dict[str, Any]]:
    """
    Hipotetik CV özeti üretip o metni embed ederek arama yapar (HyDE stratejisi).
    Normal vector search'ten farklı sonuçlar verebilir — fallback olarak kullan.
    """
    hypothetical_cv = _get_expander().hyde(query)
    vec = embed_query(hypothetical_cv)
    driver = _get_driver()
    try:
        hits = multi_label_vector_search(vec, top_k_per_label=top_k, driver=driver)
        with driver.session() as session:
            candidates = _relevance_ranked_candidates(session, hits)
        return {"hypothetical_cv": hypothetical_cv[:200] + "...", "candidates": candidates}
    finally:
        driver.close()


@tool
def cypher_search(query: str) -> dict[str, Any]:
    """
    Doğal dil sorgusunu READ-ONLY Cypher'a çevirip Memgraph'ta çalıştırır.
    Kesin filtre/kesişim/sayım soruları için kullan — örn. "AWS sertifikası
    olan VE Google'da çalışmış adaylar", "en çok yeteneği olan 5 aday".
    Benzerlik temelli aramalar için vector_search_candidates daha uygundur.
    Dönüş: {query, cypher, rows, aday_ids, error, attempts}
    """
    driver = _get_driver()
    try:
        result = _get_cypher_generator().run(query, driver=driver)
    finally:
        driver.close()
    return result.to_dict()


ALL_TOOLS = [
    expand_query,
    vector_search_candidates,
    cypher_search,
    get_candidate_profile,
    score_candidate,
    rank_candidates,
    hyde_search,
]
