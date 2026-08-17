"""Kelime tabanlı aramanın terim işleme mantığı — DB gerektirmez."""
import pytest

from src.lexical_search import lexical_search_candidates, normalize_terms, word_match


# ---------------------------------------------------------------------------
# normalize_terms
# ---------------------------------------------------------------------------

def test_normalize_lowercases_and_dedupes():
    assert normalize_terms(["Python", "  PYTHON ", "SAP"]) == ["python", "sap"]


def test_normalize_drops_generic_words():
    """Her CV'de geçen kelimeler ayırt etmez, aranmamalı."""
    assert normalize_terms(["experience", "skills", "senior", "deneyim", "Python"]) == ["python"]


def test_normalize_drops_single_char_terms():
    """'C' veya 'R' tek başına her yere eşleşir."""
    assert normalize_terms(["C", "R", "Go"]) == ["go"]


def test_normalize_handles_empty_and_none():
    assert normalize_terms([]) == []
    assert normalize_terms(None) == []


# ---------------------------------------------------------------------------
# word_match — substring gürültüsüne karşı asıl koruma
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("term,name", [
    ("api", "REST API"),
    ("api", "API Development"),
    ("git", "Git/GitHub"),
    ("aws", "AWS EC2"),
    ("sap", "SAP MM Module"),
    ("sap", "Tally and SAP"),
    ("c++", "C++ Programming"),
    ("c#", "C# .NET"),
    (".net", "ASP.NET MVC"),      # nokta zaten sınır — eşleşmeli
    (".net", "VB.NET"),
    ("machine learning", "Applied Machine Learning"),
    ("react", "React Native"),
])
def test_word_match_accepts_real_matches(term, name):
    assert word_match(term, name) is True


@pytest.mark.parametrize("term,name", [
    ("api", "Venture Capital"),        # c-API-tal
    ("api", "Group therapies"),        # ther-API-es
    ("git", "Digital illustration"),   # di-GIT-al
    ("aws", "Driving laws"),           # l-AWS
    ("aws", "chop saws"),              # s-AWS
    ("sap", "sapling nursery"),
    ("react", "Reactive programming"),
])
def test_word_match_rejects_substring_noise(term, name):
    """Ölçümde gerçekten karşılaşılan yanlış eşleşmeler."""
    assert word_match(term, name) is False


def test_word_match_empty_term():
    assert word_match("", "anything") is False


# ---------------------------------------------------------------------------
# lexical_search_candidates — skorlama ve sıralama (fake session ile)
# ---------------------------------------------------------------------------

class _FakeSession:
    def __init__(self, rows):
        self._rows = rows
        self.terms = None

    def run(self, _query, terms=None):
        self.terms = terms
        return _FakeResult(self._rows)


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def data(self):
        return self._rows


def _row(term, aday, matched, name=None):
    return {"term": term, "aday_id": aday, "name": name or aday,
            "matched": matched, "label": "Yetenek"}


def test_more_distinct_terms_ranks_higher():
    session = _FakeSession([
        _row("python", "aday_a", "python"),
        _row("sql", "aday_a", "sql"),
        _row("python", "aday_b", "python"),
    ])
    out = lexical_search_candidates(["Python", "SQL"], session)
    assert [c["id"] for c in out] == ["aday_a", "aday_b"]
    assert out[0]["matched_terms"] == ["python", "sql"]


def test_exact_match_outweighs_partial():
    session = _FakeSession([
        _row("python", "aday_exact", "python"),
        _row("python", "aday_partial", "python 3.12 programming"),
    ])
    out = lexical_search_candidates(["Python"], session)
    assert out[0]["id"] == "aday_exact"
    assert out[0]["lexical_score"] > out[1]["lexical_score"]


def test_same_term_twice_counts_once():
    """Aynı terimin iki node'da geçmesi puanı iki katına çıkarmamalı."""
    session = _FakeSession([
        _row("python", "aday_a", "python"),
        _row("python", "aday_a", "python"),
    ])
    out = lexical_search_candidates(["Python"], session)
    assert out[0]["lexical_score"] == 1.0


def test_substring_noise_is_filtered_out_of_results():
    """DB CONTAINS ile getirse bile kelime sınırı testini geçmeyen satır sayılmaz."""
    session = _FakeSession([
        _row("api", "aday_noise", "venture capital"),
        _row("api", "aday_real", "rest api"),
    ])
    out = lexical_search_candidates(["API"], session)
    assert [c["id"] for c in out] == ["aday_real"]


def test_no_usable_terms_skips_query_entirely():
    session = _FakeSession([_row("x", "aday_a", "x")])
    assert lexical_search_candidates(["experience", "C"], session) == []
    assert session.terms is None  # DB'ye hiç gidilmedi
