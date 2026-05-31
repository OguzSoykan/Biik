from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Query

from src.labels import NODE_ADAY, NODE_EGITIM, NODE_YETENEK, REL_CALISTI
from src.schema import GraphData

OUTPUT_DIR = Path("output")

router = APIRouter()


def _build_candidate(path: Path) -> dict | None:
    try:
        graph_data = GraphData.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    aday = next((e for e in graph_data.entities if e.label == NODE_ADAY), None)
    if not aday:
        return None

    name = aday.properties.get("name", path.stem)
    skills = [
        e.properties.get("name", "")
        for e in graph_data.entities
        if e.label == NODE_YETENEK
    ]
    skills = [s for s in skills if s]

    entity_by_id = {e.id: e for e in graph_data.entities}
    companies = []
    for rel in graph_data.relationships:
        if rel.type == REL_CALISTI:
            sirket = entity_by_id.get(rel.target)
            if sirket:
                companies.append({
                    "name": sirket.properties.get("name", ""),
                    "role": rel.properties.get("rol", ""),
                })

    education = []
    for e in graph_data.entities:
        if e.label == NODE_EGITIM:
            education.append({
                "degree": e.properties.get("derece", ""),
                "institution": e.properties.get("kurum", ""),
            })

    if (OUTPUT_DIR / (path.stem + ".written")).exists():
        status = "written"
    elif any(len(e.properties.get("embedding", [])) > 0 for e in graph_data.entities):
        status = "embedded"
    else:
        status = "extracted"

    return {
        "id": path.stem,
        "name": name,
        "skillCount": len(skills),
        "companyCount": len(companies),
        "status": status,
        "skills": skills,
        "companies": companies,
        "education": education,
    }


@router.get("/candidates")
def list_candidates(
    search: str = Query(default="", description="Ad soyad ile arama"),
    skill: str = Query(default="", description="Skill filtresi"),
    status: str = Query(default="", description="Durum filtresi: written | embedded | extracted"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    all_candidates = []
    for path in sorted(OUTPUT_DIR.glob("*_graph.json")):
        c = _build_candidate(path)
        if c:
            all_candidates.append(c)

    # Filtreler
    if search:
        q = search.lower()
        all_candidates = [c for c in all_candidates if q in c["name"].lower()]

    if skill:
        q = skill.lower()
        all_candidates = [
            c for c in all_candidates
            if any(q in s.lower() for s in c["skills"])
        ]

    if status:
        all_candidates = [c for c in all_candidates if c["status"] == status]

    total = len(all_candidates)
    start = (page - 1) * page_size
    end = start + page_size
    page_data = all_candidates[start:end]

    return {
        "candidates": page_data,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
    }
