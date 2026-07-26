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


@tool
def expand_query(query: str) -> dict:
    """
    Kullanıcı sorgusunu ilgili teknik terimler ve pozisyonlarla genişletir.
    Sorgu çok kısa veya belirsizse önce bu tool çağrılmalıdır.
    """
    return _get_expander().expand(query)


@tool
def vector_search_candidates(query: str, top_k: int = 20) -> list[dict[str, Any]]:
    """
    Doğal dil sorgusunu embedding'e çevirir, Memgraph vector index'lerinde
    benzer node'ları bulur ve ilgili aday ID'lerini döner.
    """
    vec = embed_query(query)
    driver = _get_driver()
    try:
        hits = multi_label_vector_search(vec, top_k_per_label=top_k, driver=driver)
        hit_ids = [h["id"] for h in hits]

        with driver.session() as session:
            result = session.run(
                """
                UNWIND $ids AS node_id
                MATCH (n {id: node_id})
                MATCH (aday:Aday)-[*1..2]-(n)
                RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
                LIMIT 20
                """,
                ids=hit_ids,
            )
            candidates = [
                {"id": r["aday_id"], "name": r["aday_name"]}
                for r in result
                if r["aday_id"]
            ]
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
    Benzer sorgulardaki geçmiş 👍/👎 feedback'leri skoru en fazla ±5 puan oynatır.
    En uygun adaylar başta gelecek şekilde puanlı liste döner.
    """
    driver = _get_driver()
    try:
        with GraphRetriever(driver=driver) as retriever:
            contexts = [
                ctx for aday_id in aday_ids
                if (ctx := retriever.get_candidate_context(aday_id))
            ]
        results = _get_scorer().score_many(query, contexts)

        # Feedback re-ranking beslemesi — hata durumunda sessizce atlanır
        try:
            from api.routes.feedback import fetch_feedbacks
            from src.scoring.feedback import apply_adjustment, feedback_adjustment

            feedbacks = fetch_feedbacks(driver, [r["id"] for r in results if r.get("id")])
            if feedbacks:
                query_vec = embed_query(query)
                for r in results:
                    fbs = feedbacks.get(r.get("id"), [])
                    if fbs:
                        apply_adjustment(r, feedback_adjustment(query_vec, fbs))
                results.sort(key=lambda x: x.get("score", 0), reverse=True)
        except Exception as e:
            print(f"  [WARN] feedback re-ranking atlandı: {e}")

        return results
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
        hit_ids = [h["id"] for h in hits]

        with driver.session() as session:
            result = session.run(
                """
                UNWIND $ids AS node_id
                MATCH (n {id: node_id})
                MATCH (aday:Aday)-[*1..2]-(n)
                RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
                LIMIT 20
                """,
                ids=hit_ids,
            )
            candidates = [
                {"id": r["aday_id"], "name": r["aday_name"]}
                for r in result
                if r["aday_id"]
            ]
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
