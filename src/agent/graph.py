from __future__ import annotations

import json
import os
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI

from src.agent.tools import ALL_TOOLS

_MODEL = "llama-3.3-70b-versatile"

_SYSTEM_PROMPT = """\
Sen BiIK adlı bir HR arama asistanısın. Kullanıcı sana aday arama sorguları yapar.

Görevin:
1. Sorguyu anla. Belirsizse expand_query ile genişlet.
2. vector_search_candidates ile ilgili adayları bul.
3. Sonuç az veya yetersizse hyde_search ile de ara (fallback).
4. rank_candidates ile adayları sırala ve puanla.
5. En iyi 5 adayı gerekçeli şekilde öner.

Kullanıcıya Türkçe yanıt ver. Teknik detayları sade tutarak açıkla.
Aday bulunamazsa bunu açıkça söyle ve sorguyu genişletmeyi teklif et.

Yanıt formatın:
- Kısa bir değerlendirme özeti (1-2 cümle)
- Top 5 aday listesi (isim, puan, 1 cümle gerekçe)
- Gerekirse ek sorgu önerileri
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
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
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


def run_agent(query: str) -> str:
    """
    Kullanıcı sorgusunu agent'a gönderir, son yanıtı döner.
    """
    graph = get_graph()
    initial_state: AgentState = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "final_answer": None,
    }
    final_state = graph.invoke(initial_state)
    last_msg = final_state["messages"][-1]
    return last_msg.content if hasattr(last_msg, "content") else str(last_msg)
