import pytest
from pydantic import ValidationError

from src.graph_validator import validate_and_normalize
from src.schema import Entity, GraphData, Relationship


def _valid_graph_dict() -> dict:
    return {
        "entities": [
            {"id": "aday_jane_doe", "label": "Aday", "properties": {"name": "Jane Doe"}},
            {"id": "skill_python", "label": "Yetenek", "properties": {"name": "Python"}},
            {"id": "sirket_google", "label": "Sirket", "properties": {"name": "Google"}},
            {"id": "egitim_itu", "label": "Egitim", "properties": {"derece": "lisans", "kurum": "İTÜ"}},
        ],
        "relationships": [
            {"source": "aday_jane_doe", "target": "skill_python", "type": "SAHIP",
             "properties": {"seviye": "expert"}},
            {"source": "aday_jane_doe", "target": "sirket_google", "type": "CALISTI", "properties": {}},
            {"source": "aday_jane_doe", "target": "egitim_itu", "type": "MEZUN", "properties": {}},
        ],
    }


# ---------------------------------------------------------------------------
# Entity validasyonu
# ---------------------------------------------------------------------------

def test_valid_entity():
    e = Entity(id="skill_python", label="Yetenek", properties={"name": "Python"})
    assert e.id == "skill_python"


def test_invalid_label_rejected():
    with pytest.raises(ValidationError):
        Entity(id="kisi_jane", label="Kisi", properties={"name": "Jane"})


def test_wrong_prefix_alias_fixed():
    # yetenek_ prefix'i otomatik skill_ olur
    e = Entity(id="yetenek_python", label="Yetenek", properties={"name": "Python"})
    assert e.id == "skill_python"


def test_missing_prefix_added():
    e = Entity(id="python", label="Yetenek", properties={"name": "Python"})
    assert e.id == "skill_python"


def test_foreign_prefix_rejected():
    # Başka tipin prefix'i taşınıyorsa otomatik düzeltilmez — hata
    with pytest.raises(ValidationError):
        Entity(id="sirket_python", label="Yetenek", properties={"name": "Python"})


def test_turkish_chars_normalized_in_id():
    e = Entity(id="sirket_Türk_Hava_Yolları", label="Sirket", properties={"name": "THY"})
    assert e.id == "sirket_turk_hava_yollari"


def test_missing_name_derived_from_id():
    e = Entity(id="sirket_tata_motors", label="Sirket", properties={})
    assert e.properties["name"] == "Tata Motors"


def test_egitim_requires_derece():
    with pytest.raises(ValidationError):
        Entity(id="egitim_itu", label="Egitim", properties={"kurum": "İTÜ"})


# ---------------------------------------------------------------------------
# Relationship validasyonu
# ---------------------------------------------------------------------------

def test_invalid_rel_type_rejected():
    with pytest.raises(ValidationError):
        Relationship(source="aday_x", target="skill_y", type="BILIYOR", properties={})


def test_sahip_seviye_validated():
    with pytest.raises(ValidationError):
        Relationship(source="aday_x", target="skill_y", type="SAHIP",
                     properties={"seviye": "guru"})


def test_sahip_seviye_lowercased():
    r = Relationship(source="aday_x", target="skill_y", type="SAHIP",
                     properties={"seviye": "Expert"})
    assert r.properties["seviye"] == "expert"


# ---------------------------------------------------------------------------
# Graph seviyesi — validate_and_normalize
# ---------------------------------------------------------------------------

def test_valid_graph_passes():
    graph, report = validate_and_normalize(_valid_graph_dict())
    assert report.ok
    assert len(graph.entities) == 4
    assert len(graph.relationships) == 3


def test_dangling_edge_dropped_with_warning():
    data = _valid_graph_dict()
    data["relationships"].append(
        {"source": "aday_jane_doe", "target": "skill_nonexistent", "type": "SAHIP", "properties": {}}
    )
    graph, report = validate_and_normalize(data)
    assert report.ok
    assert len(graph.relationships) == 3
    assert any("dangling" in w for w in report.warnings)


def test_reversed_relationship_flipped():
    data = _valid_graph_dict()
    data["relationships"][0] = {
        "source": "skill_python", "target": "aday_jane_doe", "type": "SAHIP", "properties": {}
    }
    graph, report = validate_and_normalize(data)
    assert report.ok
    rel = [r for r in graph.relationships if r.type == "SAHIP"][0]
    assert rel.source == "aday_jane_doe"
    assert rel.target == "skill_python"
    assert any("ters yönlü" in w for w in report.warnings)


def test_wrong_endpoint_labels_dropped():
    data = _valid_graph_dict()
    data["relationships"].append(
        {"source": "sirket_google", "target": "egitim_itu", "type": "SAHIP", "properties": {}}
    )
    graph, report = validate_and_normalize(data)
    assert report.ok
    assert len(graph.relationships) == 3
    assert any("uç label" in w for w in report.warnings)


def test_missing_aday_is_error():
    data = _valid_graph_dict()
    data["entities"] = [e for e in data["entities"] if e["label"] != "Aday"]
    _, report = validate_and_normalize(data)
    assert not report.ok
    assert any("Aday" in e for e in report.errors)


def test_multiple_aday_is_error():
    data = _valid_graph_dict()
    data["entities"].append(
        {"id": "aday_john_smith", "label": "Aday", "properties": {"name": "John Smith"}}
    )
    _, report = validate_and_normalize(data)
    assert not report.ok


def test_duplicate_entities_merged():
    data = _valid_graph_dict()
    data["entities"].append(
        {"id": "skill_python", "label": "Yetenek", "properties": {"name": "Python", "extra": "x"}}
    )
    graph, report = validate_and_normalize(data)
    assert report.ok
    assert len([e for e in graph.entities if e.id == "skill_python"]) == 1
    assert any("duplicate entity" in w for w in report.warnings)


def test_invalid_entity_reported_as_error():
    data = _valid_graph_dict()
    data["entities"].append({"id": "x", "label": "Meslek", "properties": {}})
    _, report = validate_and_normalize(data)
    assert not report.ok
    assert any("entity[" in e for e in report.errors)


def test_graphdata_roundtrip_with_embedding():
    # embed edilmiş output dosyaları yeni şemadan geçmeli
    data = _valid_graph_dict()
    data["entities"][1]["properties"]["embedding"] = [0.1] * 8
    gd = GraphData.model_validate(data)
    assert gd.entities[1].properties["embedding"] == [0.1] * 8
