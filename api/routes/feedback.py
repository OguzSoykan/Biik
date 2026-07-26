from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.labels import NODE_ADAY, NODE_GERIBILDIRIM, REL_HAKKINDA
from src.vector_search import embed_query

logger = logging.getLogger(__name__)

router = APIRouter()


class FeedbackRequest(BaseModel):
    session_id: str | None = None
    query: str = Field(..., min_length=1, max_length=1000)
    aday_id: str = Field(..., pattern=r"^aday_[a-z0-9_]+$")
    verdict: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)


def _get_driver():
    from api.routes.write import get_writer
    return get_writer()._driver


@router.post("/feedback")
async def submit_feedback(body: FeedbackRequest):
    """
    HR kullanıcısının bir aday önerisi hakkındaki 👍/👎 geri bildirimini kaydeder.

    Memgraph'a (:GeriBildirim)-[:HAKKINDA]->(:Aday) yazılır. Sorgu embed edilip
    feedback node'unda saklanır — benzer sorgularda re-ranking beslemesi için
    (bkz. src/scoring/feedback.py).
    """
    # Gizlilik: comment içeriği loglanmaz, yalnızca DB'ye yazılır
    logger.info("[FEEDBACK] aday=%s verdict=%s", body.aday_id, body.verdict)

    def _write() -> dict:
        try:
            query_embedding = embed_query(body.query)
        except Exception as e:
            logger.warning("[FEEDBACK] sorgu embed edilemedi, benzerlik beslemesi devre dışı: %s", e)
            query_embedding = None

        driver = _get_driver()
        feedback_id = f"feedback_{uuid.uuid4().hex[:12]}"
        with driver.session() as session:
            aday = session.run(
                f"MATCH (a:{NODE_ADAY} {{id: $id}}) RETURN a.id AS id",
                id=body.aday_id,
            ).single()
            if not aday:
                raise LookupError(f"Aday bulunamadı: {body.aday_id}")

            session.run(
                f"""
                MATCH (a:{NODE_ADAY} {{id: $aday_id}})
                CREATE (f:{NODE_GERIBILDIRIM} {{
                    id: $id, query: $query, verdict: $verdict, comment: $comment,
                    session_id: $session_id, query_embedding: $query_embedding,
                    timestamp: $timestamp
                }})-[:{REL_HAKKINDA}]->(a)
                """,
                id=feedback_id,
                aday_id=body.aday_id,
                query=body.query,
                verdict=body.verdict,
                comment=body.comment,
                session_id=body.session_id,
                query_embedding=query_embedding,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        return {"id": feedback_id, "aday_id": body.aday_id, "verdict": body.verdict,
                "status": "recorded"}

    try:
        return await asyncio.to_thread(_write)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Feedback kaydedilemedi")
        raise HTTPException(status_code=502, detail=f"Feedback kaydedilemedi: {e}")


@router.get("/feedback/stats")
async def feedback_stats():
    """Aday başına 👍/👎 sayıları (net'e göre azalan)."""
    def _read() -> list[dict]:
        driver = _get_driver()
        with driver.session() as session:
            rows = session.run(
                f"""
                MATCH (f:{NODE_GERIBILDIRIM})-[:{REL_HAKKINDA}]->(a:{NODE_ADAY})
                RETURN a.id AS aday_id, a.name AS aday_name,
                       count(CASE WHEN f.verdict = 'up' THEN 1 END) AS up,
                       count(CASE WHEN f.verdict = 'down' THEN 1 END) AS down
                ORDER BY up - down DESC
                """
            )
            return [
                {"aday_id": r["aday_id"], "aday_name": r["aday_name"],
                 "up": r["up"], "down": r["down"], "net": r["up"] - r["down"]}
                for r in rows
            ]

    try:
        stats = await asyncio.to_thread(_read)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"İstatistik okunamadı: {e}")
    return {"total_candidates_with_feedback": len(stats), "stats": stats}


# ---------------------------------------------------------------------------
# Re-ranking beslemesi — tools.rank_candidates tarafından kullanılır
# ---------------------------------------------------------------------------

def fetch_feedbacks(driver, aday_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    """
    Verilen adayların feedback'lerini {aday_id: [{verdict, query_embedding}]} döner.
    Hata durumunda boş dict — re-ranking sessizce atlanır.
    """
    if not aday_ids:
        return {}
    try:
        with driver.session() as session:
            rows = session.run(
                f"""
                UNWIND $ids AS aid
                MATCH (f:{NODE_GERIBILDIRIM})-[:{REL_HAKKINDA}]->(a:{NODE_ADAY} {{id: aid}})
                RETURN a.id AS aday_id, f.verdict AS verdict,
                       f.query_embedding AS query_embedding
                """,
                ids=aday_ids,
            )
            result: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                result.setdefault(r["aday_id"], []).append(
                    {"verdict": r["verdict"], "query_embedding": r["query_embedding"]}
                )
            return result
    except Exception as e:
        logger.warning("[FEEDBACK] feedback okunamadı, re-ranking atlanıyor: %s", e)
        return {}
