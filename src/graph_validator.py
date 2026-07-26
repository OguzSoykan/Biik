from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import ValidationError

from src.labels import NODE_ADAY, REL_ENDPOINTS
from src.schema import Entity, GraphData, Relationship


@dataclass
class ValidationReport:
    """errors: düzeltilemeyen sorunlar (extraction yeniden denenmeli)
    warnings: otomatik düzeltilen/atlanan sorunlar (bilgi amaçlı)"""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        return f"{len(self.errors)} hata, {len(self.warnings)} uyarı"


def _format_pydantic_error(exc: ValidationError) -> str:
    return "; ".join(e.get("msg", str(e)) for e in exc.errors())


def validate_and_normalize(raw: dict | GraphData) -> tuple[GraphData, ValidationReport]:
    """
    Ham LLM çıktısını (dict) veya mevcut bir GraphData'yı doğrular ve normalize eder.

    Otomatik düzeltmeler (warning): duplicate entity birleştirme, dangling edge
    atma, ters yönlü ilişkiyi çevirme, uç label'ı uyumsuz ilişkiyi atma.
    Düzeltilemeyenler (error): geçersiz label/tip/ID/property, Aday sayısı ≠ 1.

    Her durumda geçerli parçalardan oluşan bir GraphData döner; report.ok False
    ise sonuç Memgraph'a yazılmamalıdır.
    """
    report = ValidationReport()

    if isinstance(raw, GraphData):
        raw = raw.model_dump()

    # ---- Entity'ler: tek tek parse et, hatalıyı raporla ----
    entities: list[Entity] = []
    for i, item in enumerate(raw.get("entities") or []):
        try:
            entities.append(Entity.model_validate(item))
        except ValidationError as exc:
            ident = item.get("id", f"index {i}") if isinstance(item, dict) else f"index {i}"
            report.errors.append(f"entity[{ident}]: {_format_pydantic_error(exc)}")

    # ---- Duplicate entity birleştirme (aynı id) ----
    by_id: dict[str, Entity] = {}
    for e in entities:
        if e.id in by_id:
            merged = {**e.properties, **by_id[e.id].properties}
            by_id[e.id].properties = merged
            report.warnings.append(f"duplicate entity birleştirildi: {e.id}")
        else:
            by_id[e.id] = e
    entities = list(by_id.values())
    label_by_id = {e.id: e.label for e in entities}

    # ---- Relationship'ler ----
    relationships: list[Relationship] = []
    seen_rels: set[tuple[str, str, str]] = set()
    for i, item in enumerate(raw.get("relationships") or []):
        try:
            rel = Relationship.model_validate(item)
        except ValidationError as exc:
            ident = (
                f"{item.get('source', '?')}-[{item.get('type', '?')}]->{item.get('target', '?')}"
                if isinstance(item, dict)
                else f"index {i}"
            )
            report.errors.append(f"relationship[{ident}]: {_format_pydantic_error(exc)}")
            continue

        # Dangling edge kontrolü
        missing = [nid for nid in (rel.source, rel.target) if nid not in label_by_id]
        if missing:
            report.warnings.append(
                f"dangling edge atıldı: {rel.source}-[{rel.type}]->{rel.target} "
                f"(eksik node: {', '.join(missing)})"
            )
            continue

        # Uç label kontrolü — ters yönlüyse çevir, uyumsuzsa at
        exp_src, exp_tgt = REL_ENDPOINTS[rel.type]
        src_label, tgt_label = label_by_id[rel.source], label_by_id[rel.target]
        if (src_label, tgt_label) == (exp_tgt, exp_src) and exp_src != exp_tgt:
            rel = Relationship(
                source=rel.target, target=rel.source, type=rel.type, properties=rel.properties
            )
            report.warnings.append(
                f"ters yönlü ilişki çevrildi: {rel.source}-[{rel.type}]->{rel.target}"
            )
            src_label, tgt_label = label_by_id[rel.source], label_by_id[rel.target]
        if (src_label, tgt_label) != (exp_src, exp_tgt):
            report.warnings.append(
                f"uç label'ı uyumsuz ilişki atıldı: {src_label}-[{rel.type}]->{tgt_label} "
                f"(beklenen: {exp_src}->{exp_tgt})"
            )
            continue

        key = (rel.source, rel.type, rel.target)
        if key in seen_rels:
            report.warnings.append(f"duplicate ilişki atıldı: {rel.source}-[{rel.type}]->{rel.target}")
            continue
        seen_rels.add(key)
        relationships.append(rel)

    # ---- Aday sayısı ----
    aday_count = sum(1 for e in entities if e.label == NODE_ADAY)
    if aday_count == 0:
        report.errors.append("Graph'ta hiç Aday node'u yok — CV sahibi çıkarılamamış.")
    elif aday_count > 1:
        aday_ids = [e.id for e in entities if e.label == NODE_ADAY]
        report.errors.append(
            f"Graph'ta {aday_count} Aday node'u var (beklenen: 1): {', '.join(aday_ids)}"
        )

    graph = GraphData.model_construct(entities=entities, relationships=relationships)
    return graph, report
