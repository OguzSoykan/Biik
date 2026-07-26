from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.agent.graph import run_agent

logger = logging.getLogger(__name__)

router = APIRouter()


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    session_id: str | None = Field(
        default=None,
        description="Önceki konuşmaya devam etmek için cevaptaki session_id'yi geri gönder.",
    )


@router.post("/recommend")
async def recommend(body: RecommendRequest, debug: bool = False):
    """
    LangGraph agent → yapılandırılmış öneri döner.

    session_id verilirse konuşma hafızası korunur (takip soruları çalışır).
    debug=true → tool_trace (hangi tool, hangi argüman, kaç ms) cevaba eklenir.

    Response: {query, answer, session_id, candidates: [{id, name, score,
    breakdown, evidence, unverified, ozet, guclu_yonler, eksikler, oneri}]}
    """
    try:
        result = await asyncio.to_thread(run_agent, body.query, body.session_id)
    except Exception as e:
        logger.exception("Agent hatası: %s", e)
        raise HTTPException(
            status_code=502,
            detail="Öneri üretilemedi — sistem yöneticisine başvurun (detay loglarda).",
        )

    payload = {
        "query": body.query,
        "answer": result.get("answer", ""),
        "session_id": result.get("session_id"),
        "candidates": result.get("candidates", []),
    }
    if debug:
        payload["tool_trace"] = result.get("tool_trace", [])
    return payload
