from __future__ import annotations

import re
from typing import List, Literal

from pydantic import BaseModel, Field, model_validator

from src.labels import (
    ALL_NODE_LABELS,
    ALL_REL_TYPES,
    LABEL_ID_PREFIX,
    NODE_ADAY,
    PREFIX_ALIASES,
    REL_SAHIP,
    REQUIRED_PROPS,
    SEVIYE_VALUES,
)

# Literal tipleri — src/labels.py ile senkron (aşağıdaki assert'ler garanti eder)
NodeLabel = Literal["Aday", "Yetenek", "Sirket", "Pozisyon", "Egitim", "Sertifika", "Proje"]
RelType = Literal[
    "SAHIP", "CALISTI", "POZISYONUNDA", "MEZUN", "TAMAMLADI", "PROJEDE_YER_ALDI",
    "KULLANDI", "SERTIFIKA_KANITLAR", "EGITIM_KAZANDIRDI", "POZISYON_GEREKTIRIYOR",
    "PROJE_SIRKET", "POZISYON_SIRKET",
]

assert set(NodeLabel.__args__) == ALL_NODE_LABELS, "NodeLabel ile labels.py senkron değil"
assert set(RelType.__args__) == ALL_REL_TYPES, "RelType ile labels.py senkron değil"

_ID_PATTERN = re.compile(
    r"^(aday|skill|sirket|pozisyon|egitim|sertifika|proje)_[a-z0-9_]+$"
)

_TURKISH_MAP = str.maketrans("şıöüçğŞİÖÜÇĞâÂîÎûÛ", "sioucgsioucgaaiiuu")


def normalize_id(raw: str) -> str:
    """
    Ham ID'yi CLAUDE.md ID formatına çeker:
    lowercase, Türkçe karakter → ASCII, geçersiz karakterler → underscore.
    Prefix EKLEMEZ — prefix düzeltmesi label bilgisi gerektirir (Entity içinde).
    """
    s = str(raw).strip().translate(_TURKISH_MAP).lower()
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def fix_id_prefix(node_id: str, label: str) -> str:
    """yetenek_ → skill_ gibi alias düzeltmesi; prefix hiç yoksa label'dan ekler."""
    expected = LABEL_ID_PREFIX.get(label)
    if expected is None:
        return node_id

    head, _, rest = node_id.partition("_")
    if head == expected and rest:
        return node_id
    if head in PREFIX_ALIASES and PREFIX_ALIASES[head] == expected and rest:
        return f"{expected}_{rest}"
    # Başka bir tipin prefix'ini taşıyorsa dokunma — bunu validasyon yakalasın
    if head in LABEL_ID_PREFIX.values() and rest:
        return node_id
    return f"{expected}_{node_id}"


def name_from_id(node_id: str) -> str:
    """'sirket_tata_motors' → 'Tata Motors'"""
    return node_id.split("_", 1)[-1].replace("_", " ").title()


class Entity(BaseModel):
    id: str
    label: NodeLabel
    properties: dict = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data):
        if not isinstance(data, dict):
            return data
        label = data.get("label")
        raw_id = data.get("id")
        if isinstance(raw_id, str) and raw_id:
            node_id = normalize_id(raw_id)
            if isinstance(label, str) and label in ALL_NODE_LABELS:
                node_id = fix_id_prefix(node_id, label)
            data["id"] = node_id

        props = data.get("properties")
        if props is None:
            props = {}
        if isinstance(props, dict) and isinstance(label, str):
            # Eksik name'i ID'den türet (name zorunlu olan label'lar için)
            if (
                "name" in REQUIRED_PROPS.get(label, ())
                and not str(props.get("name") or "").strip()
                and isinstance(data.get("id"), str)
            ):
                props = {**props, "name": name_from_id(data["id"])}
            data["properties"] = props
        return data

    @model_validator(mode="after")
    def _validate(self):
        if not _ID_PATTERN.match(self.id):
            raise ValueError(
                f"Geçersiz ID formatı: '{self.id}' — beklenen: {{prefix}}_{{isim}} (lowercase)"
            )
        expected_prefix = LABEL_ID_PREFIX[self.label]
        if not self.id.startswith(expected_prefix + "_"):
            raise ValueError(
                f"ID prefix'i label ile uyumsuz: '{self.id}' ({self.label} için '{expected_prefix}_' bekleniyor)"
            )
        for prop in REQUIRED_PROPS[self.label]:
            if not str(self.properties.get(prop) or "").strip():
                raise ValueError(
                    f"'{self.id}' ({self.label}) için zorunlu property eksik: '{prop}'"
                )
        return self


class Relationship(BaseModel):
    source: str
    target: str
    type: RelType
    properties: dict = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data):
        if not isinstance(data, dict):
            return data
        for key in ("source", "target"):
            value = data.get(key)
            if isinstance(value, str) and value:
                node_id = normalize_id(value)
                head, _, rest = node_id.partition("_")
                if head in PREFIX_ALIASES and rest:
                    node_id = f"{PREFIX_ALIASES[head]}_{rest}"
                data[key] = node_id
        props = data.get("properties")
        if isinstance(props, dict) and isinstance(props.get("seviye"), str):
            props["seviye"] = props["seviye"].strip().lower()
        if props is None:
            data["properties"] = {}
        return data

    @model_validator(mode="after")
    def _validate(self):
        if self.type == REL_SAHIP:
            seviye = self.properties.get("seviye")
            if seviye is not None and seviye not in SEVIYE_VALUES:
                raise ValueError(
                    f"SAHIP.seviye geçersiz: '{seviye}' — izin verilenler: {sorted(SEVIYE_VALUES)}"
                )
        return self


class GraphData(BaseModel):
    entities: List[Entity]
    relationships: List[Relationship]

    def aday_count(self) -> int:
        return sum(1 for e in self.entities if e.label == NODE_ADAY)
