from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.agent.graph import run_agent

router = APIRouter()


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000,
                       description="Aday arama sorgusu — doğal dil, Türkçe veya İngilizce.")


@router.post("/recommend")
async def recommend(body: RecommendRequest):
    """
    LangGraph agent'ı çalıştırır:
    query expansion → vector search → GraphRAG traversal → LLM scoring → öneri.
    """
    try:
        answer = await asyncio.to_thread(run_agent, body.query)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Agent hatası: {e}")

    return {"query": body.query, "answer": answer}
