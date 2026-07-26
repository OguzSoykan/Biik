from unittest.mock import MagicMock

from src.embed_text import embed_text_for
from src.openai_embedder import OpenAIEmbedder
from src.schema import GraphData


# ---------------------------------------------------------------------------
# embed_text_for — label bazlı metin üretimi
# ---------------------------------------------------------------------------

def test_egitim_uses_derece_and_kurum():
    text = embed_text_for("Egitim", {"derece": "lisans", "kurum": "İTÜ"}, "egitim_itu")
    assert text == "lisans İTÜ"


def test_egitim_without_name_not_empty():
    # Eski bug: Egitim'de name yok diye atlanıyordu — artık derece'den üretiliyor
    text = embed_text_for("Egitim", {"derece": "yüksek lisans"}, "egitim_odtu")
    assert text == "yüksek lisans"


def test_proje_combines_name_and_aciklama():
    text = embed_text_for("Proje", {"name": "Smart Parking", "aciklama": "IoT park sistemi"}, "proje_x")
    assert text == "Smart Parking IoT park sistemi"


def test_sertifika_uses_name():
    text = embed_text_for("Sertifika", {"name": "AWS Cloud Practitioner"}, "sertifika_aws")
    assert text == "AWS Cloud Practitioner"


def test_missing_name_falls_back_to_id():
    text = embed_text_for("Yetenek", {}, "skill_machine_learning")
    assert text == "Machine Learning"


def test_no_text_and_no_id_returns_empty():
    assert embed_text_for("Yetenek", {}, "") == ""


# ---------------------------------------------------------------------------
# OpenAIEmbedder — batch davranışı (OpenAI client mock'lu)
# ---------------------------------------------------------------------------

def _make_embedder_with_mock() -> tuple[OpenAIEmbedder, MagicMock]:
    embedder = OpenAIEmbedder.__new__(OpenAIEmbedder)  # __init__'i (API key) atla
    client = MagicMock()

    def fake_create(model, input):
        response = MagicMock()
        response.data = [
            MagicMock(index=i, embedding=[float(i)] * 4) for i in range(len(input))
        ]
        return response

    client.embeddings.create.side_effect = fake_create
    embedder.client = client
    return embedder, client


def test_embed_covers_egitim_and_sertifika():
    embedder, client = _make_embedder_with_mock()
    gd = GraphData.model_validate({
        "entities": [
            {"id": "aday_jane_doe", "label": "Aday", "properties": {"name": "Jane"}},
            {"id": "egitim_itu", "label": "Egitim", "properties": {"derece": "lisans", "kurum": "İTÜ"}},
            {"id": "sertifika_aws", "label": "Sertifika", "properties": {"name": "AWS Certified"}},
            {"id": "skill_python", "label": "Yetenek", "properties": {"name": "Python"}},
        ],
        "relationships": [],
    })
    result = embedder.embed(gd)

    by_id = {e.id: e for e in result.entities}
    assert "embedding" not in by_id["aday_jane_doe"].properties  # Aday embed edilmez
    assert len(by_id["egitim_itu"].properties["embedding"]) == 4
    assert len(by_id["sertifika_aws"].properties["embedding"]) == 4
    assert len(by_id["skill_python"].properties["embedding"]) == 4
    # 3 metin tek batch'te gitti
    assert client.embeddings.create.call_count == 1


def test_embed_skips_already_embedded():
    embedder, client = _make_embedder_with_mock()
    gd = GraphData.model_validate({
        "entities": [
            {"id": "aday_jane_doe", "label": "Aday", "properties": {"name": "Jane"}},
            {"id": "skill_python", "label": "Yetenek",
             "properties": {"name": "Python", "embedding": [0.5] * 4}},
            {"id": "skill_go", "label": "Yetenek", "properties": {"name": "Go"}},
        ],
        "relationships": [],
    })
    result = embedder.embed(gd)

    by_id = {e.id: e for e in result.entities}
    assert by_id["skill_python"].properties["embedding"] == [0.5] * 4  # dokunulmadı
    assert len(by_id["skill_go"].properties["embedding"]) == 4
    (_, kwargs) = client.embeddings.create.call_args
    assert kwargs["input"] == ["Go"]


def test_embed_texts_batches_of_100():
    embedder, client = _make_embedder_with_mock()
    vectors = embedder.embed_texts([f"text {i}" for i in range(250)])
    assert len(vectors) == 250
    assert client.embeddings.create.call_count == 3  # 100 + 100 + 50
