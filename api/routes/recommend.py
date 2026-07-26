from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.agent.graph import run_agent

router = APIRouter()


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)


@router.post("/recommend")
async def recommend(body: RecommendRequest):
    """
    LangGraph agent → yapılandırılmış öneri döner.
    Response: {query, answer, candidates: [{id, name, score, ozet, guclu_yonler, eksikler, oneri}]}
    """
    try:
        result = await asyncio.to_thread(run_agent, body.query)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Agent hatası: {e}")

    return {
        "query": body.query,
        "answer": result.get("answer", ""),
        "candidates": result.get("candidates", []),
    }
