from src.scoring.deterministic import (
    Requirements,
    requirements_from_expansion,
    score_candidate,
)


def _ctx(**overrides) -> dict:
    base = {
        "id": "aday_jane_doe",
        "name": "Jane Doe",
        "skills": [
            {"id": "skill_python", "name": "Python", "seviye": "expert", "sure_yil": 5},
            {"id": "skill_docker", "name": "Docker", "seviye": None, "sure_yil": None},
        ],
        "positions": [
            {"id": "pozisyon_backend_engineer", "name": "Backend Engineer",
             "required_skills": ["Python"], "sirket": "Google"},
        ],
        "companies": [
            {"id": "sirket_google", "name": "Google", "rol": "Engineer",
             "baslangic": "2018", "bitis": "2023"},
        ],
        "education": [
            {"id": "egitim_itu", "derece": "lisans", "kurum": "İTÜ",
             "learned_skills": ["Python"]},
        ],
        "certificates": [
            {"id": "sertifika_aws", "name": "AWS Certified", "proven_skills": ["AWS"]},
        ],
        "projects": [
            {"id": "proje_api", "name": "API Platform", "used_skills": ["Python", "Docker"]},
        ],
    }
    base.update(overrides)
    return base


def _req(**overrides) -> Requirements:
    defaults = dict(raw_query="Python bilen backend mühendisi",
                    skills=["Python"], positions=["Backend Engineer"], min_years=None)
    defaults.update(overrides)
    return Requirements(**defaults)


# ---------------------------------------------------------------------------
# requirements_from_expansion
# ---------------------------------------------------------------------------

def test_min_years_parsed_from_query():
    req = requirements_from_expansion(
        "en az 5 yıl deneyimli Python geliştirici",
        {"core_skills": ["Python"], "related_positions": []},
    )
    assert req.min_years == 5.0


def test_no_year_in_query():
    req = requirements_from_expansion("Python geliştirici", {"core_skills": ["Python"]})
    assert req.min_years is None


# ---------------------------------------------------------------------------
# Determinizm
# ---------------------------------------------------------------------------

def test_score_is_deterministic():
    req, ctx = _req(), _ctx()
    r1 = score_candidate(req, ctx)
    r2 = score_candidate(req, ctx)
    assert r1 == r2


def test_full_match_scores_high():
    result = score_candidate(_req(), _ctx())
    assert result["score"] >= 80
    assert result["breakdown"]["skill_match"] is not None
    assert result["breakdown"]["experience_match"] is None  # yıl kriteri yok


def test_no_match_scores_low():
    result = score_candidate(_req(skills=["Rust"], positions=["Embedded Engineer"]), _ctx())
    assert result["score"] < 20


# ---------------------------------------------------------------------------
# Seviye ve kanıt yönü
# ---------------------------------------------------------------------------

def test_expert_scores_higher_than_novice():
    req = _req(positions=[])
    ctx_expert = _ctx(skills=[{"name": "Python", "seviye": "expert", "sure_yil": None}])
    ctx_novice = _ctx(skills=[{"name": "Python", "seviye": "novice", "sure_yil": None}])
    assert (
        score_candidate(req, ctx_expert)["score"]
        > score_candidate(req, ctx_novice)["score"]
    )


def test_evidence_backed_skill_scores_higher():
    req = _req(positions=[])
    with_evidence = _ctx()          # Python: proje + eğitim kanıtlı
    without_evidence = _ctx(projects=[], education=[], certificates=[])
    assert (
        score_candidate(req, with_evidence)["score"]
        > score_candidate(req, without_evidence)["score"]
    )


def test_evidence_lines_are_human_readable():
    result = score_candidate(_req(), _ctx())
    joined = " | ".join(result["evidence"])
    assert "SAHIP(expert)" in joined
    assert "KULLANDI(proje_api)" in joined
    assert "EGITIM_KAZANDIRDI(egitim_itu)" in joined


# ---------------------------------------------------------------------------
# Deneyim kriteri — null-aware
# ---------------------------------------------------------------------------

def test_experience_met():
    result = score_candidate(_req(min_years=3), _ctx())  # 2018-2023 = 5 yıl
    assert result["breakdown"]["experience_match"] == 1.0
    assert result["unverified"] == []


def test_experience_partial():
    result = score_candidate(_req(min_years=10), _ctx())  # 5/10
    assert result["breakdown"]["experience_match"] == 0.5


def test_unverifiable_experience_not_penalized():
    """Tarih verisi yoksa deneyim bileşeni ağırlıktan düşer, 0 verilmez."""
    ctx_no_dates = _ctx(companies=[{"name": "Google", "baslangic": None, "bitis": None}])
    with_criterion = score_candidate(_req(min_years=5), ctx_no_dates)
    without_criterion = score_candidate(_req(min_years=None), ctx_no_dates)

    assert with_criterion["breakdown"]["experience_match"] is None
    assert any("doğrulanamadı" in u for u in with_criterion["unverified"])
    # Cezalandırma yok: skor, kriter hiç olmasaydı çıkacak skorla aynı
    assert with_criterion["score"] == without_criterion["score"]


# ---------------------------------------------------------------------------
# Uygulanamayan bileşenler
# ---------------------------------------------------------------------------

def test_empty_requirements_scores_zero():
    result = score_candidate(_req(skills=[], positions=[], min_years=None), _ctx())
    assert result["score"] == 0
    assert all(v is None for v in result["breakdown"].values())
