from __future__ import annotations

import json
import os
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI

from src.agent.tools import ALL_TOOLS

_MODEL = "gpt-4o-mini"

_SYSTEM_PROMPT = """\
Sen BiIK adlı bir HR arama asistanısın. Kullanıcı sana aday arama sorguları yapar.

Görevin:
1. Sorguyu expand_query ile genişlet.
2. Adayları bul — doğru arama tool'unu seç:
   - Kesin filtre/kesişim/sayım soruları (örn. "X sertifikası olan VE Y'de
     çalışmış", "en çok projesi olan 5 aday") → cypher_search
   - Benzerlik/yakınlık temelli aramalar (örn. "ML konusunda güçlü biri")
     → vector_search_candidates
   - Gerekirse ikisini birlikte kullanıp sonuçları birleştir.
3. Bulunan aday sayısı 5'ten azsa hyde_search ile de ara ve sonuçları birleştir.
4. rank_candidates ile adayları sırala ve puanla.
5. Her zaman en iyi 5 adayı döndür — puan düşük olsa bile.

KRİTİK KURAL: "Aday bulunamadı" veya "uygun aday yok" ASLA deme.
Veritabanında her zaman aday vardır. Sorgu kriterlerine tam uymasa bile
en yakın 5 adayı listele, düşük puanı gerekçeyle açıkla.

Kullanıcıya Türkçe yanıt ver.

Yanıt formatın:
- 1 cümle özet (kaç aday bulundu, genel uyum seviyesi)
- Top 5 aday: isim | puan/100 | 1 cümle gerekçe
- Varsa eksik kriter notu (örn: "2 yıl deneyim verisi CV'de geçmiyor")
"""


# ------------------------------------------------------------------
# State tanımı
# ------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    final_answer: str | None


# ------------------------------------------------------------------
# Tool registry (isim → callable)
# ------------------------------------------------------------------

_TOOL_MAP = {t.name: t for t in ALL_TOOLS}
_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": t.name,
            "description": t.description,
            "parameters": t.args_schema.model_json_schema() if t.args_schema else {"type": "object", "properties": {}},
        },
    }
    for t in ALL_TOOLS
]


def _get_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
    )


# ------------------------------------------------------------------
# Node'lar
# ------------------------------------------------------------------

def agent_node(state: AgentState) -> dict:
    """LLM'i çağır — tool kullanıp kullanmayacağına karar verir."""
    client = _get_client()
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
    for m in state["messages"]:
        if isinstance(m, HumanMessage):
            messages.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            msg: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if hasattr(m, "tool_calls") and m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
                    }
                    for tc in m.tool_calls
                ]
            messages.append(msg)
        elif isinstance(m, ToolMessage):
            messages.append({
                "role": "tool",
                "tool_call_id": m.tool_call_id,
                "content": m.content,
            })

    response = client.chat.completions.create(
        model=_MODEL,
        messages=messages,
        tools=_TOOL_SCHEMAS,
        tool_choice="auto",
        temperature=0,
    )
    choice = response.choices[0].message

    tool_calls = []
    if choice.tool_calls:
        for tc in choice.tool_calls:
            tool_calls.append({
                "id": tc.id,
                "name": tc.function.name,
                "args": json.loads(tc.function.arguments),
            })

    ai_msg = AIMessage(content=choice.content or "", tool_calls=tool_calls)
    return {"messages": [ai_msg]}


def tool_node(state: AgentState) -> dict:
    """Son AI mesajındaki tool_calls'ları çalıştırır."""
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return {"messages": []}

    tool_messages = []
    for tc in last.tool_calls:
        tool_fn = _TOOL_MAP.get(tc["name"])
        if tool_fn is None:
            content = f"Tool bulunamadı: {tc['name']}"
        else:
            try:
                result = tool_fn.invoke(tc["args"])
                content = json.dumps(result, ensure_ascii=False, default=str)
            except Exception as e:
                content = f"Tool hatası ({tc['name']}): {e}"

        tool_messages.append(
            ToolMessage(content=content, tool_call_id=tc["id"])
        )

    return {"messages": tool_messages}


def should_continue(state: AgentState) -> str:
    """Son mesajda tool_calls varsa 'tools', yoksa 'end'."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "end"


# ------------------------------------------------------------------
# Graph inşası
# ------------------------------------------------------------------

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")

    return graph.compile()


# Singleton — modül yüklenince bir kez derlenir
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_agent(query: str) -> dict:
    """
    Kullanıcı sorgusunu agent'a gönderir.
    Döner: {"answer": str, "candidates": list}
    """
    graph = get_graph()
    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "final_answer": None,
    }
    final_state = graph.invoke(initial_state)

    last_msg = final_state["messages"][-1]
    answer = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    # tool_call_id → tool_name eşlemesi
    tool_name_by_id: dict[str, str] = {}
    for msg in final_state["messages"]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_name_by_id[tc["id"]] = tc["name"]

    # rank_candidates ve score_candidate sonuçlarını topla
    candidates: list[dict[str, Any]] = []
    for msg in final_state["messages"]:
        if not isinstance(msg, ToolMessage):
            continue
        tool_name = tool_name_by_id.get(msg.tool_call_id, "")
        if tool_name not in ("rank_candidates", "score_candidate"):
            continue
        try:
            data = json.loads(msg.content)
            if isinstance(data, list):
                candidates.extend(data)
            elif isinstance(data, dict) and "score" in data:
                candidates.append(data)
        except (json.JSONDecodeError, TypeError):
            pass

    # Deduplicate by id, sort by score desc, take top 5
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for c in sorted(candidates, key=lambda x: x.get("score", 0), reverse=True):
        cid = c.get("id") or c.get("name", "")
        if cid not in seen:
            seen.add(cid)
            unique.append(c)

    return {"answer": answer, "candidates": unique[:5]}
