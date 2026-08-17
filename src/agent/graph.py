from __future__ import annotations

import json
import logging
import os
import time
import uuid
from operator import add
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from openai import OpenAI

from src.agent.tools import ALL_TOOLS
from src.config import get_chat_model

logger = logging.getLogger(__name__)

_MAX_ITERATIONS = 8
_MIN_SCORE = 30  # bu puanın altındaki adaylar sonuç listesine girmez

_SYSTEM_PROMPT = """\
Sen BiIK adlı bir HR arama asistanısın. Kullanıcı sana aday arama sorguları yapar.
Konuşma hafızan vardır — kullanıcı önceki sorulara atıfta bulunabilir
("bunlardan Ankara'da olanlar?" gibi); bağlamı önceki mesajlardan takip et.

Görevin:
1. Sorguyu expand_query ile genişlet (yalnızca benzerlik temelli aramalarda gerekli).
2. Adayları bul — doğru arama tool'unu seç:
   - KESİN kritere dayanan sorular → cypher_search. Şunlar KESİN kriterdir:
     * Kişi adı ("Mehmet adlı aday", "Ayşe'nin CV'si", tek başına bir isim)
     * Belirli üniversite/okul ("MEF Üniversitesi mezunu")
     * Belirli şirket ("Google'da çalışmış")
     * Belirli sertifika ("AWS sertifikası olan")
     * MESLEK/unvan ("doktor", "avukat", "hemşire", "öğretmen") — meslekler
       eğitim derecesi ve iş rollerinde saklıdır, cypher_search bunu bilir
     * Kesişim/sayım ("X VE Y", "en çok projesi olan 5 aday")
   - Benzerlik/yakınlık temelli aramalar (örn. "ML konusunda güçlü biri",
     "deneyimli backend developer") → vector_search_candidates
3. Sorgu benzerlik temelliyse ve bulunan aday 5'ten azsa hyde_search ile de ara.
   KESİN kriter sorgularında hyde_search ve vector_search KULLANMA —
   alakasız adayları karıştırır.
4. rank_candidates ile adayları sırala ve puanla. cypher_search aday döndürdüyse
   o adayları MUTLAKA dahil et: kriteri karşıladıkları KESİNDİR, puanı düşük olsa
   bile listele.
5. En iyi 5 adayı döndür.

Dürüstlük kuralları:
- cypher_search bir adayı yapısal kriterle (isim/üniversite/şirket/sertifika)
  bulduysa o kriteri karşıladığını KABUL et. "Kriteri karşılamıyor" DEME —
  yalnızca genel uygunluk/puan hakkında yorum yap.
- YALNIZCA kriterleri en azından kısmen karşılayan adayları öner. Ana kriteri
  hiç karşılamayan (çok düşük puanlı) adayı listeye KOYMA — sayıyı doldurmak
  için alakasız aday ekleme; uygun aday azsa az göster ve bunu söyle.
- Araçlar hata veriyorsa (örn. veritabanı bağlantısı yok) veya veritabanı
  gerçekten boşsa bunu AÇIKÇA söyle — aday uydurma, olmayan sonucu varmış
  gibi gösterme.

Kullanıcıya Türkçe yanıt ver.

Yanıt formatın:
- 1 cümle özet (kaç aday bulundu, genel uyum seviyesi)
- Top 5 aday: isim | puan/100 | 1 cümle gerekçe
- Varsa eksik kriter notu (örn: "2 yıl deneyim verisi CV'de geçmiyor")
"""

_FINAL_PROMPT = """\
Konuşmadaki arama ve puanlama sonuçlarına dayanarak SON cevabı üret.
SADECE şu JSON formatında yanıt ver:
{"answer": "<kullanıcıya Türkçe, formatlı nihai cevap>",
 "candidate_ids": ["<aday_id>", ...]}

candidate_ids: cevapta önerdiğin adayların ID'leri, en iyiden kötüye sıralı, en fazla 5.
Yalnızca kriterleri en azından kısmen karşılayanları koy — çok düşük puanlı /
alakasız adayları sayı doldurmak için EKLEME.
Hiç aday bulunamadıysa candidate_ids boş liste olur ve answer bunu dürüstçe açıklar.
"""


# ------------------------------------------------------------------
# State tanımı
# ------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iterations: int
    scored_candidates: Annotated[list[dict], add]
    tool_trace: Annotated[list[dict], add]
    final: dict | None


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


def _to_openai_messages(messages: list[BaseMessage]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": _SYSTEM_PROMPT}]
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            msg: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
                    }
                    for tc in m.tool_calls
                ]
            out.append(msg)
        elif isinstance(m, ToolMessage):
            out.append({
                "role": "tool",
                "tool_call_id": m.tool_call_id,
                "content": m.content,
            })
    return out


# ------------------------------------------------------------------
# Node'lar
# ------------------------------------------------------------------

def agent_node(state: AgentState) -> dict:
    """LLM'i çağır — tool kullanıp kullanmayacağına karar verir."""
    client = _get_client()
    response = client.chat.completions.create(
        model=get_chat_model(),
        messages=_to_openai_messages(state["messages"]),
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
    return {"messages": [ai_msg], "iterations": state.get("iterations", 0) + 1}


def tool_node(state: AgentState) -> dict:
    """Son AI mesajındaki tool_calls'ları çalıştırır; trace ve skorları toplar."""
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return {"messages": []}

    tool_messages = []
    scored: list[dict] = []
    trace: list[dict] = []

    for tc in last.tool_calls:
        tool_fn = _TOOL_MAP.get(tc["name"])
        started = time.monotonic()
        if tool_fn is None:
            content = f"Tool bulunamadı: {tc['name']}"
            result = None
        else:
            try:
                result = tool_fn.invoke(tc["args"])
                content = json.dumps(result, ensure_ascii=False, default=str)
            except Exception as e:
                result = None
                content = (
                    f"Tool hatası ({tc['name']}): {e}. "
                    "Veritabanına erişilemiyorsa bunu kullanıcıya dürüstçe bildir."
                )

        elapsed_ms = round((time.monotonic() - started) * 1000)
        trace.append({
            "tool": tc["name"],
            "args": {k: str(v)[:120] for k, v in (tc["args"] or {}).items()},
            "ms": elapsed_ms,
            "result_chars": len(content),
        })
        logger.info(
            "[AGENT-TOOL] %s args=%s süre=%dms sonuç=%d karakter",
            tc["name"], tc["args"], elapsed_ms, len(content),
        )

        # rank_candidates / score_candidate çıktıları state'te birikir —
        # final cevap bu havuzdan candidate detaylarını alır
        if tc["name"] in ("rank_candidates", "score_candidate") and result is not None:
            if isinstance(result, list):
                scored.extend(r for r in result if isinstance(r, dict))
            elif isinstance(result, dict) and "score" in result:
                scored.append(result)

        tool_messages.append(ToolMessage(content=content, tool_call_id=tc["id"]))

    return {"messages": tool_messages, "scored_candidates": scored, "tool_trace": trace}


def final_node(state: AgentState) -> dict:
    """Yapılandırılmış final: {answer, candidate_ids} — serbest metin parse edilmez."""
    client = _get_client()
    messages = _to_openai_messages(state["messages"])
    messages.append({"role": "user", "content": _FINAL_PROMPT})
    try:
        response = client.chat.completions.create(
            model=get_chat_model(),
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = json.loads(response.choices[0].message.content or "{}")
        final = {
            "answer": str(raw.get("answer", "")),
            "candidate_ids": [str(c) for c in raw.get("candidate_ids", [])][:5],
        }
    except Exception as e:
        logger.error("[AGENT-FINAL] yapılandırılmış cevap üretilemedi: %s", e)
        final = {"answer": f"Cevap üretilemedi: {e}", "candidate_ids": []}

    return {"final": final, "messages": [AIMessage(content=final["answer"])]}


def should_continue(state: AgentState) -> str:
    """Tool çağrısı varsa ve iterasyon sınırı aşılmadıysa devam; yoksa final."""
    last = state["messages"][-1]
    if (
        isinstance(last, AIMessage)
        and last.tool_calls
        and state.get("iterations", 0) < _MAX_ITERATIONS
    ):
        return "tools"
    if state.get("iterations", 0) >= _MAX_ITERATIONS:
        logger.warning("[AGENT] iterasyon sınırına ulaşıldı (%d) — final'e geçiliyor", _MAX_ITERATIONS)
    return "final"


# ------------------------------------------------------------------
# Graph inşası
# ------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("final", final_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "final": "final"})
    graph.add_edge("tools", "agent")
    graph.add_edge("final", END)

    return graph.compile(checkpointer=MemorySaver())


# Singleton — modül yüklenince bir kez derlenir (MemorySaver hafızası burada yaşar)
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_agent(query: str, session_id: str | None = None) -> dict:
    """
    Kullanıcı sorgusunu agent'a gönderir.

    session_id verilirse aynı konuşma hafızası (thread) üzerinden devam edilir —
    "bunlardan Ankara'da olanlar?" gibi takip soruları çalışır. Verilmezse yeni
    bir session açılır ve ID cevapta döner.

    Döner: {"answer", "candidates", "session_id", "tool_trace"}
    """
    graph = get_graph()
    session_id = session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "iterations": 0,
            "final": None,
        },
        config=config,
    )

    final = final_state.get("final") or {"answer": "", "candidate_ids": []}

    # Skorlanmış aday havuzundan, final'in seçtiği ID sırasıyla detayları getir
    scored_by_id: dict[str, dict] = {}
    for c in final_state.get("scored_candidates", []):
        cid = c.get("id") or c.get("name", "")
        if cid and cid not in scored_by_id:
            scored_by_id[cid] = c

    # Önce final'in seçtikleri (en iyiler), ardından puanlanmış DİĞER tüm adaylar
    # skora göre — UI ilk 5'i gösterir, "tümünü göster" ile geri kalan açılır.
    candidates = [scored_by_id[cid] for cid in final["candidate_ids"] if cid in scored_by_id]
    picked = {c.get("id") for c in candidates}
    rest = sorted(
        (c for cid, c in scored_by_id.items() if cid not in picked),
        key=lambda x: x.get("score", 0),
        reverse=True,
    )
    candidates.extend(rest)

    # Ana kriteri karşılamayan (eşik altı) adaylar sonuçtan elenir — "0 puanlı
    # aday neden listede?" durumunu engeller. Eşik, "hayır" bandının altıdır.
    candidates = [c for c in candidates if c.get("score", 0) >= _MIN_SCORE]

    return {
        "answer": final["answer"],
        "candidates": candidates,
        "session_id": session_id,
        "tool_trace": final_state.get("tool_trace", []),
    }
