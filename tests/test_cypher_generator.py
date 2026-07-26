from unittest.mock import MagicMock

import pytest

from src.cypher_generator import (
    GRAPH_SCHEMA_TEXT,
    CypherGenerator,
    CypherGuardError,
    collect_aday_ids,
    guard_cypher,
    strip_markdown,
)
from src.labels import ALL_NODE_LABELS, ALL_REL_TYPES


# ---------------------------------------------------------------------------
# Şema metni — labels.py'dan otomatik derleme
# ---------------------------------------------------------------------------

def test_schema_text_contains_all_labels_and_rel_types():
    for label in ALL_NODE_LABELS:
        assert f":{label}" in GRAPH_SCHEMA_TEXT
    for rel_type in ALL_REL_TYPES:
        assert f":{rel_type}" in GRAPH_SCHEMA_TEXT


# ---------------------------------------------------------------------------
# Guard — read-only zorlaması
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_cypher", [
    "CREATE (n:Aday {id: 'aday_x'})",
    "MERGE (n:Yetenek {id: 'skill_x'})",
    "MATCH (n:Aday) DELETE n",
    "MATCH (n:Aday) DETACH DELETE n",
    "MATCH (n:Aday) SET n.name = 'x'",
    "MATCH (n:Aday) REMOVE n.name",
    "DROP INDEX ON :Aday(id)",
    "CALL vector_search.search('idx', 5, [0.1])",
    "MATCH (n) FOREACH (x IN [1] | SET n.a = x)",
])
def test_guard_rejects_write_queries(bad_cypher):
    with pytest.raises(CypherGuardError):
        guard_cypher(bad_cypher)


def test_guard_rejects_non_match_start():
    with pytest.raises(CypherGuardError):
        guard_cypher("RETURN 1")


def test_guard_allows_read_query_and_adds_limit():
    result = guard_cypher("MATCH (a:Aday) RETURN a.id AS aday_id")
    assert result.endswith("LIMIT 50")


def test_guard_keeps_existing_limit():
    result = guard_cypher("MATCH (a:Aday) RETURN a.id LIMIT 5")
    assert result.count("LIMIT") == 1
    assert "LIMIT 5" in result


def test_guard_ignores_keywords_inside_strings():
    # name içinde 'delete' geçmesi sorgunun reddedilmesine yol açmamalı
    result = guard_cypher(
        "MATCH (y:Yetenek) WHERE toLower(y.name) CONTAINS 'delete' RETURN y.id"
    )
    assert "LIMIT 50" in result


def test_guard_allows_optional_match_start():
    result = guard_cypher("OPTIONAL MATCH (a:Aday) RETURN a.id LIMIT 1")
    assert result.startswith("OPTIONAL MATCH")


def test_strip_markdown_fences():
    assert strip_markdown("```cypher\nMATCH (n) RETURN n\n```") == "MATCH (n) RETURN n"
    assert strip_markdown("MATCH (n) RETURN n;") == "MATCH (n) RETURN n"


# ---------------------------------------------------------------------------
# collect_aday_ids
# ---------------------------------------------------------------------------

def test_collect_aday_ids_from_rows():
    rows = [
        {"aday_id": "aday_jane", "score": 3},
        {"aday_id": "aday_john", "nested": {"x": "aday_jane"}},
        {"other": "skill_python", "list": ["aday_ali"]},
    ]
    assert collect_aday_ids(rows) == ["aday_jane", "aday_john", "aday_ali"]


# ---------------------------------------------------------------------------
# CypherGenerator.run — LLM ve driver mock'lu
# ---------------------------------------------------------------------------

def _make_generator(llm_outputs: list[str]) -> CypherGenerator:
    gen = CypherGenerator.__new__(CypherGenerator)
    gen.model = "test"
    client = MagicMock()
    responses = []
    for text in llm_outputs:
        r = MagicMock()
        r.choices = [MagicMock(message=MagicMock(content=text))]
        responses.append(r)
    client.chat.completions.create.side_effect = responses
    gen.client = client
    return gen


def _make_driver(rows_or_exc):
    driver = MagicMock()
    session = MagicMock()
    driver.session.return_value.__enter__ = MagicMock(return_value=session)
    driver.session.return_value.__exit__ = MagicMock(return_value=False)
    if isinstance(rows_or_exc, Exception):
        session.run.side_effect = rows_or_exc
    else:
        records = []
        for row in rows_or_exc:
            rec = MagicMock()
            rec.data.return_value = row
            records.append(rec)
        session.run.return_value = records
    return driver, session


def test_run_happy_path():
    gen = _make_generator(["MATCH (a:Aday) RETURN a.id AS aday_id LIMIT 5"])
    driver, _ = _make_driver([{"aday_id": "aday_jane"}])
    result = gen.run("adaylar", driver)
    assert result.error is None
    assert result.rows == [{"aday_id": "aday_jane"}]
    assert result.aday_ids == ["aday_jane"]
    assert result.attempts == 1


def test_run_self_corrects_on_db_error():
    gen = _make_generator([
        "MATCH (a:Aday RETURN a.id",                       # bozuk syntax
        "MATCH (a:Aday) RETURN a.id AS aday_id LIMIT 5",   # düzeltilmiş
    ])
    driver = MagicMock()
    session = MagicMock()
    driver.session.return_value.__enter__ = MagicMock(return_value=session)
    driver.session.return_value.__exit__ = MagicMock(return_value=False)
    rec = MagicMock()
    rec.data.return_value = {"aday_id": "aday_jane"}
    session.run.side_effect = [Exception("SyntaxError: line 1"), [rec]]

    result = gen.run("adaylar", driver)
    assert result.error is None
    assert result.attempts == 2
    assert result.aday_ids == ["aday_jane"]
    # Hata mesajı self-correction turunda LLM'e geri verildi
    second_call = gen.client.chat.completions.create.call_args_list[1]
    assert "SyntaxError" in second_call.kwargs["messages"][-1]["content"]


def test_run_returns_error_after_two_failures():
    gen = _make_generator([
        "CREATE (n:Aday {id: 'x'})",   # guard reddeder
        "MERGE (n:Aday {id: 'x'})",    # guard yine reddeder
    ])
    driver, session = _make_driver([])
    result = gen.run("adaylar", driver)
    assert result.error is not None
    assert result.rows == []
    session.run.assert_not_called()


def test_run_strips_embedding_from_rows():
    gen = _make_generator(["MATCH (y:Yetenek) RETURN y LIMIT 5"])
    driver, _ = _make_driver([
        {"y": {"id": "skill_python", "name": "Python", "embedding": [0.1] * 8}}
    ])
    result = gen.run("yetenekler", driver)
    assert result.rows == [{"y": {"id": "skill_python", "name": "Python"}}]
