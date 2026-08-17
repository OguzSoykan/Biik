"""RRF füzyonu — iki sıralı aday listesini tek sıraya indirme mantığı."""
from src.agent.tools import _RRF_K, rrf_fuse


def _v(cid, relevance=1.0):
    return {"id": cid, "name": cid.upper(), "relevance": relevance}


def _l(cid, score=1.0, terms=None):
    return {"id": cid, "name": cid.upper(), "lexical_score": score,
            "matched_terms": terms or ["python"]}


def test_candidate_in_both_sources_outranks_single_source():
    """Asıl fayda: hem anlamsal yakın hem terimi birebir taşıyan aday öne gelir."""
    vector = [_v("a"), _v("b")]
    lexical = [_l("b"), _l("c")]
    out = rrf_fuse(vector, lexical, limit=10)
    # b iki kaynakta da var → iki RRF katkısı alır
    assert out[0]["id"] == "b"
    assert out[0]["source"] == "both"


def test_sources_are_labelled():
    out = rrf_fuse([_v("a")], [_l("c")], limit=10)
    by_id = {c["id"]: c for c in out}
    assert by_id["a"]["source"] == "vector"
    assert by_id["c"]["source"] == "lexical"


def test_lexical_only_candidate_can_beat_low_ranked_vector():
    """Kelime kaynağının 1. adayı, vektörün 5. adayını geçebilmeli —
    sona eklemede bu mümkün değildi."""
    vector = [_v(f"v{i}") for i in range(1, 6)]   # v1..v5
    lexical = [_l("lex1")]
    out = rrf_fuse(vector, lexical, limit=10)
    ids = [c["id"] for c in out]
    assert ids.index("lex1") < ids.index("v5")


def test_vector_order_preserved_within_source():
    vector = [_v("a"), _v("b"), _v("c")]
    out = rrf_fuse(vector, [], limit=10)
    assert [c["id"] for c in out] == ["a", "b", "c"]


def test_limit_is_respected():
    vector = [_v(f"v{i}") for i in range(20)]
    lexical = [_l(f"l{i}") for i in range(20)]
    assert len(rrf_fuse(vector, lexical, limit=15)) == 15


def test_empty_inputs():
    assert rrf_fuse([], [], limit=10) == []
    assert [c["id"] for c in rrf_fuse([_v("a")], [], limit=10)] == ["a"]
    assert [c["id"] for c in rrf_fuse([], [_l("z")], limit=10)] == ["z"]


def test_source_specific_fields_are_carried():
    out = rrf_fuse([_v("a", relevance=2.5)], [_l("a", score=3.0, terms=["sap", "abap"])], limit=5)
    entry = out[0]
    assert entry["relevance"] == 2.5
    assert entry["lexical_score"] == 3.0
    assert entry["matched_terms"] == ["sap", "abap"]


def test_fusion_score_matches_rrf_formula():
    """İki kaynakta 1. sırada olan adayın skoru 2/(k+1) olmalı."""
    out = rrf_fuse([_v("a")], [_l("a")], limit=5)
    assert out[0]["fusion_score"] == round(2.0 / (_RRF_K + 1), 5)


def test_ties_broken_deterministically():
    """Aynı skorlu adaylar her çalıştırmada aynı sırada gelmeli."""
    first = [c["id"] for c in rrf_fuse([_v("b"), _v("a")], [_l("a"), _l("b")], limit=5)]
    second = [c["id"] for c in rrf_fuse([_v("b"), _v("a")], [_l("a"), _l("b")], limit=5)]
    assert first == second
