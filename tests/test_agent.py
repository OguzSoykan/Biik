"""
Agent orkestrasyon testleri — OpenAI client ve tool'lar mock'lu.
Gerçek LLM/Memgraph çağrısı yapılmaz.
"""
import json
from unittest.mock import MagicMock, patch

import pytest

import src.agent.graph as agent_graph


def _llm_response(content: str | None = None, tool_calls: list[dict] | None = None):
    """OpenAI chat.completions.create dönüşü taklidi."""
    msg = MagicMock()
    msg.content = content
    if tool_calls:
        tcs = []
        for tc in tool_calls:
            m = MagicMock()
            m.id = tc["id"]
            m.function.name = tc["name"]
            m.function.arguments = json.dumps(tc["args"])
            tcs.append(m)
        msg.tool_calls = tcs
    else:
        msg.tool_calls = None
    response = MagicMock()
    response.choices = [MagicMock(message=msg)]
    return response


def _final_json(answer="Sonuç", ids=None):
    return _llm_response(content=json.dumps({"answer": answer, "candidate_ids": ids or []}))


@pytest.fixture(autouse=True)
def fresh_graph():
    """Her test kendi MemorySaver'ıyla temiz graph kullanır."""
    agent_graph._graph = None
    yield
    agent_graph._graph = None


@pytest.fixture
def fake_tool():
    """expand_query tool'unu sahte, hızlı bir tool'la değiştirir."""
    tool = MagicMock()
    tool.invoke.return_value = {"expanded_terms": ["python"], "all_terms": "python"}
    with patch.dict(agent_graph._TOOL_MAP, {"expand_query": tool}):
        yield tool


def _run_with_llm(responses, query="Python bilen aday", session_id=None):
    client = MagicMock()
    client.chat.completions.create.side_effect = responses
    with patch.object(agent_graph, "_get_client", return_value=client):
        result = agent_graph.run_agent(query, session_id=session_id)
    return result, client


# ---------------------------------------------------------------------------
# Temel akış
# ---------------------------------------------------------------------------

def test_loop_reaches_final(fake_tool):
    result, client = _run_with_llm([
        _llm_response(tool_calls=[{"id": "t1", "name": "expand_query", "args": {"query": "python"}}]),
        _llm_response(content="Bitti"),          # tool çağrısı yok → final'e gider
        _final_json(answer="2 aday bulundu", ids=[]),
    ])
    assert result["answer"] == "2 aday bulundu"
    assert result["session_id"]
    assert fake_tool.invoke.called
    assert client.chat.completions.create.call_count == 3


def test_tool_trace_collected(fake_tool):
    result, _ = _run_with_llm([
        _llm_response(tool_calls=[{"id": "t1", "name": "expand_query", "args": {"query": "python"}}]),
        _llm_response(content="Bitti"),
        _final_json(),
    ])
    assert len(result["tool_trace"]) == 1
    assert result["tool_trace"][0]["tool"] == "expand_query"
    assert "ms" in result["tool_trace"][0]


def test_iteration_limit_forces_final(fake_tool):
    """LLM sonsuza kadar tool çağırmak istese bile 8 iterasyonda final'e zorlanır."""
    endless = [
        _llm_response(tool_calls=[{"id": f"t{i}", "name": "expand_query", "args": {"query": "x"}}])
        for i in range(20)
    ]
    responses = endless[:agent_graph._MAX_ITERATIONS] + [_final_json(answer="Sınırda bitti")]
    result, client = _run_with_llm(responses)
    assert result["answer"] == "Sınırda bitti"
    # 8 agent turu + 1 final çağrısı
    assert client.chat.completions.create.call_count == agent_graph._MAX_ITERATIONS + 1


def test_final_ids_come_first_then_remaining_scored():
    """Final'in seçtikleri başta gelir, ardından puanlanmış DİĞER adaylar skora göre.

    UI ilk 5'i gösterip gerisini 'tümünü göster' ile açtığı için cevap kırpılmaz.
    """
    rank_tool = MagicMock()
    rank_tool.invoke.return_value = [
        {"id": "aday_jane", "name": "Jane", "score": 90},
        {"id": "aday_john", "name": "John", "score": 70},
    ]
    with patch.dict(agent_graph._TOOL_MAP, {"rank_candidates": rank_tool}):
        result, _ = _run_with_llm([
            _llm_response(tool_calls=[{"id": "t1", "name": "rank_candidates",
                                       "args": {"query": "q", "aday_ids": ["aday_jane", "aday_john"]}}]),
            _llm_response(content="Bitti"),
            _final_json(answer="1 aday", ids=["aday_john"]),  # final sadece John'u seçti
        ])
    # John final'in seçimi olduğu için başta; Jane puanı daha yüksek olsa da arkada
    assert [c["id"] for c in result["candidates"]] == ["aday_john", "aday_jane"]
    assert result["candidates"][0]["score"] == 70


def test_low_scoring_candidates_are_filtered_out():
    """Eşik altı (alakasız) adaylar cevaba girmez — 0 puanlı kart gösterilmez."""
    rank_tool = MagicMock()
    rank_tool.invoke.return_value = [
        {"id": "aday_jane", "name": "Jane", "score": 90},
        {"id": "aday_zero", "name": "Zero", "score": 0},
        {"id": "aday_low", "name": "Low", "score": agent_graph._MIN_SCORE - 1},
    ]
    with patch.dict(agent_graph._TOOL_MAP, {"rank_candidates": rank_tool}):
        result, _ = _run_with_llm([
            _llm_response(tool_calls=[{"id": "t1", "name": "rank_candidates",
                                       "args": {"query": "q", "aday_ids": ["aday_jane"]}}]),
            _llm_response(content="Bitti"),
            _final_json(answer="1 aday", ids=["aday_jane"]),
        ])
    assert [c["id"] for c in result["candidates"]] == ["aday_jane"]


def test_final_llm_failure_returns_graceful_error(fake_tool):
    result, _ = _run_with_llm([
        _llm_response(content="Bitti"),
        Exception("API down"),  # final node LLM çağrısı patlar
    ])
    assert "Cevap üretilemedi" in result["answer"]
    assert result["candidates"] == []


def test_tool_error_is_reported_not_raised():
    broken_tool = MagicMock()
    broken_tool.invoke.side_effect = ConnectionError("Memgraph down")
    with patch.dict(agent_graph._TOOL_MAP, {"expand_query": broken_tool}):
        result, client = _run_with_llm([
            _llm_response(tool_calls=[{"id": "t1", "name": "expand_query", "args": {"query": "x"}}]),
            _llm_response(content="Veritabanına erişilemiyor"),
            _final_json(answer="Veritabanına erişilemiyor, aday listeleyemiyorum"),
        ])
    # Hata exception olarak yükselmedi; tool mesajı olarak LLM'e iletildi
    tool_msg = client.chat.completions.create.call_args_list[1].kwargs["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert "Memgraph down" in tool_msg["content"]
    assert "erişilemiyor" in result["answer"]


# ---------------------------------------------------------------------------
# Hafıza — aynı session_id ikinci soruda ilk sorunun bağlamını taşır
# ---------------------------------------------------------------------------

def test_session_memory_carries_context(fake_tool):
    result1, _ = _run_with_llm(
        [_llm_response(content="Bitti"), _final_json(answer="İlk cevap")],
        query="Python bilen adaylar",
    )
    session_id = result1["session_id"]

    result2, client2 = _run_with_llm(
        [_llm_response(content="Bitti"), _final_json(answer="Takip cevabı")],
        query="bunlardan Ankara'da olanlar?",
        session_id=session_id,
    )
    assert result2["session_id"] == session_id

    # İkinci turda LLM'e giden mesajlar ilk soruyu da içermeli
    sent = client2.chat.completions.create.call_args_list[0].kwargs["messages"]
    user_contents = [m["content"] for m in sent if m["role"] == "user"]
    assert any("Python bilen adaylar" in c for c in user_contents)
    assert any("Ankara" in c for c in user_contents)


def test_new_session_does_not_leak_previous_context(fake_tool):
    _run_with_llm(
        [_llm_response(content="Bitti"), _final_json()],
        query="Python bilen adaylar",
    )
    result2, client2 = _run_with_llm(
        [_llm_response(content="Bitti"), _final_json()],
        query="Java bilen adaylar",  # session_id YOK → yeni thread
    )
    sent = client2.chat.completions.create.call_args_list[0].kwargs["messages"]
    user_contents = [m["content"] for m in sent if m["role"] == "user"]
    assert not any("Python" in c for c in user_contents)
