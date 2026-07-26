import pytest
from pydantic import ValidationError

from api.routes.feedback import FeedbackRequest
from src.scoring.feedback import (
    apply_adjustment,
    cosine_similarity,
    feedback_adjustment,
)


# ---------------------------------------------------------------------------
# Request validasyonu
# ---------------------------------------------------------------------------

def test_valid_feedback_request():
    body = FeedbackRequest(query="Python dev", aday_id="aday_jane_doe", verdict="up")
    assert body.verdict == "up"


@pytest.mark.parametrize("bad", [
    {"query": "x", "aday_id": "skill_python", "verdict": "up"},   # yanlış prefix
    {"query": "x", "aday_id": "aday_jane", "verdict": "maybe"},   # geçersiz verdict
    {"query": "", "aday_id": "aday_jane", "verdict": "up"},       # boş query
])
def test_invalid_feedback_request(bad):
    with pytest.raises(ValidationError):
        FeedbackRequest(**bad)


# ---------------------------------------------------------------------------
# cosine_similarity
# ---------------------------------------------------------------------------

def test_cosine_identical_vectors():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_cosine_orthogonal_and_invalid():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0


# ---------------------------------------------------------------------------
# feedback_adjustment — yön ve sınırlar
# ---------------------------------------------------------------------------

_VEC = [1.0, 0.0, 0.0]


def _fb(verdict, emb=_VEC):
    return {"verdict": verdict, "query_embedding": emb}


def test_positive_feedback_increases():
    assert feedback_adjustment(_VEC, [_fb("up"), _fb("up")]) == 2.0


def test_negative_feedback_decreases():
    assert feedback_adjustment(_VEC, [_fb("down")]) == -1.0


def test_adjustment_capped_at_plus_minus_five():
    assert feedback_adjustment(_VEC, [_fb("up")] * 20) == 5.0
    assert feedback_adjustment(_VEC, [_fb("down")] * 20) == -5.0


def test_dissimilar_query_feedback_ignored():
    orthogonal = [0.0, 1.0, 0.0]  # cosine 0 < 0.85 eşiği
    assert feedback_adjustment(_VEC, [_fb("up", orthogonal)] * 3) == 0.0


def test_missing_embedding_ignored():
    assert feedback_adjustment(_VEC, [_fb("up", None)]) == 0.0


# ---------------------------------------------------------------------------
# apply_adjustment
# ---------------------------------------------------------------------------

def test_apply_adjustment_updates_score_and_breakdown():
    scored = {"score": 80, "breakdown": {"skill_match": 1.0}}
    result = apply_adjustment(scored, 3.0)
    assert result["score"] == 83
    assert result["breakdown"]["feedback_adjustment"] == 3.0


def test_apply_adjustment_clamps_to_bounds():
    assert apply_adjustment({"score": 98}, 5.0)["score"] == 100
    assert apply_adjustment({"score": 2}, -5.0)["score"] == 0


def test_zero_adjustment_is_noop():
    scored = {"score": 70, "breakdown": {}}
    result = apply_adjustment(scored, 0.0)
    assert result["score"] == 70
    assert "feedback_adjustment" not in result["breakdown"]
