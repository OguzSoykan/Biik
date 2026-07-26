from __future__ import annotations

import asyncio
import os

from fastapi import APIRouter, HTTPException, Query
from neo4j import GraphDatabase
from pydantic import BaseModel, Field

from src.cypher_generator import CypherGenerator
from src.vector_search import embed_query, multi_label_vector_search

router = APIRouter()

_cypher_gen: CypherGenerator | None = None


def get_cypher_generator() -> CypherGenerator:
    global _cypher_gen
    if _cypher_gen is None:
        _cypher_gen = CypherGenerator()
    return _cypher_gen

_DEFAULT_URI = "bolt://localhost:7687"
_driver = None


def get_driver():
    global _driver
    if _driver is None:
        uri = os.getenv("MEMGRAPH_URI", _DEFAULT_URI)
        user = os.getenv("MEMGRAPH_USER", "")
        password = os.getenv("MEMGRAPH_PASSWORD", "")
        auth = (user, password) if user else None
        _driver = GraphDatabase.driver(uri, auth=auth)
    return _driver


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=10, ge=1, le=50)
    labels: list[str] | None = Field(
        default=None,
        description="Hangi node label'larında arama yapılacak. None → tümü.",
    )


@router.post("/search")
async def search(body: SearchRequest):
    """
    Doğal dil query'sini embed eder, Memgraph vector index'lerinde arar.
    Her hit için o node'a bağlı Aday listesini de döner (GraphRAG ön adımı).
    """
    try:
        query_vec = embed_query(body.query)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding hatası: {e}")

    try:
        hits = multi_label_vector_search(
            query_vec,
            labels=body.labels,
            top_k_per_label=body.top_k,
            driver=get_driver(),
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Vector search hatası: {e}")

    # Her hit için Memgraph'ta bağlı Aday'ları çek
    enriched = []
    try:
        with get_driver().session() as session:
            for hit in hits:
                node_id = hit["id"]
                # Herhangi bir yönde 1-2 hop ile Aday'a ulaş
                result = session.run(
                    """
                    MATCH (n {id: $id})
                    MATCH path = (aday:Aday)-[*1..2]-(n)
                    RETURN DISTINCT aday.id AS aday_id,
                           aday.name AS aday_name
                    LIMIT 20
                    """,
                    id=node_id,
                )
                candidates = [
                    {"id": r["aday_id"], "name": r["aday_name"]}
                    for r in result
                    if r["aday_id"]
                ]
                enriched.append({**hit, "matched_candidates": candidates})
    except Exception as e:
        # Memgraph erişilemezse sadece vector hits dön
        print(f"  [WARN] Aday enrichment atlandı: {e}")
        enriched = hits

    return {
        "query": body.query,
        "total_hits": len(enriched),
        "results": enriched,
    }


@router.get("/search/cypher")
async def search_cypher(q: str = Query(..., min_length=1, max_length=500)):
    """
    Text→Cypher→Result→Text hattının debug/demo endpoint'i.
    Ara adımların hepsi görünür: üretilen Cypher, ham row'lar, aday ID'leri.
    """
    generator = get_cypher_generator()
    try:
        result = await asyncio.to_thread(generator.run, q, get_driver())
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Cypher search hatası: {e}")

    payload = result.to_dict()
    payload["answer"] = (
        f"{len(result.aday_ids)} aday bulundu."
        if result.error is None
        else f"Sorgu çalıştırılamadı: {result.error}"
    )
    return payload
