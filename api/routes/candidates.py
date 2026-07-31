from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, Query
from neo4j import GraphDatabase

from src.graph_retriever import GraphRetriever
from src.labels import REL_CALISTI, REL_MEZUN, REL_SAHIP

_DEFAULT_URI = "bolt://localhost:7687"

router = APIRouter()

# Tek driver — modül seviyesinde tembel oluşturulur, istekler arası paylaşılır.
_driver = None


def _get_driver():
    global _driver
    if _driver is None:
        uri = os.getenv("MEMGRAPH_URI", _DEFAULT_URI)
        user = os.getenv("MEMGRAPH_USER", "")
        password = os.getenv("MEMGRAPH_PASSWORD", "")
        auth = (user, password) if user else None
        _driver = GraphDatabase.driver(uri, auth=auth)
    return _driver


# Adayları doğrudan Memgraph'tan listeler. Filtre WHERE, sayfalama SKIP/LIMIT
# ile DB tarafında yapılır; ilişkiler pattern comprehension ile çekilir
# (kartezyen çarpım olmadan).
_WHERE = (
    f"WHERE ($search = '' OR toLower(coalesce(a.name, '')) CONTAINS toLower($search)) "
    f"AND ($skill = '' OR size("
    f"[(a)-[:{REL_SAHIP}]->(y:Yetenek) "
    f"WHERE toLower(coalesce(y.name, '')) CONTAINS toLower($skill) | y]) > 0)"
)

_COUNT_QUERY = f"MATCH (a:Aday) {_WHERE} RETURN count(a) AS total"

_PAGE_QUERY = f"""
MATCH (a:Aday)
{_WHERE}
WITH a ORDER BY coalesce(a.name, a.id)
SKIP $skip LIMIT $page_size
RETURN a.id AS id,
       coalesce(a.name, a.id) AS name,
       [(a)-[:{REL_SAHIP}]->(y:Yetenek) | y.name] AS skills,
       [(a)-[c:{REL_CALISTI}]->(s:Sirket) | {{name: s.name, role: c.rol}}] AS companies,
       [(a)-[:{REL_MEZUN}]->(e:Egitim) | {{degree: e.derece, institution: e.kurum}}] AS education
"""


@router.get("/candidates")
def list_candidates(
    search: str = Query(default="", description="Ad soyad ile arama"),
    skill: str = Query(default="", description="Skill filtresi"),
    status: str = Query(default="", description="Durum filtresi: written | embedded | extracted"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    # Graph'taki adaylar her zaman "written" (Memgraph'a yazılmış) sayılır.
    # Farklı bir durum istenirse eşleşme olmaz → boş liste döner.
    if status and status != "written":
        return {
            "candidates": [],
            "total": 0,
            "page": page,
            "page_size": page_size,
            "total_pages": 1,
        }

    driver = _get_driver()
    params = {"search": search, "skill": skill}

    with driver.session() as session:
        total = session.run(_COUNT_QUERY, **params).single()["total"]
        rows = session.run(
            _PAGE_QUERY,
            **params,
            skip=(page - 1) * page_size,
            page_size=page_size,
        ).data()

    candidates = []
    for r in rows:
        skills = [s for s in (r.get("skills") or []) if s]
        companies = [c for c in (r.get("companies") or []) if c and c.get("name")]
        education = [e for e in (r.get("education") or []) if e and (e.get("degree") or e.get("institution"))]
        candidates.append({
            "id": r["id"],
            "name": r["name"],
            "skillCount": len(skills),
            "companyCount": len(companies),
            "status": "written",
            "skills": skills,
            "companies": companies,
            "education": education,
        })

    return {
        "candidates": candidates,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
    }


def _skill_name(s: dict) -> str:
    name = s.get("name")
    if name:
        return name
    # İsimsiz Yetenek → ID'den türet: skill_machine_learning → machine learning
    sid = s.get("id") or ""
    return sid.split("_", 1)[-1].replace("_", " ").strip()


@router.get("/candidates/{aday_id}")
def get_candidate(aday_id: str):
    """Tek bir adayın tam profili — arama sonucu kartından da açılabilsin diye.
    Beceriler, şirketler, eğitim + pozisyonlar, sertifikalar ve projeler dahil."""
    driver = _get_driver()
    with GraphRetriever(driver=driver) as retriever:
        ctx = retriever.get_candidate_context(aday_id)

    if not ctx:
        raise HTTPException(status_code=404, detail="Aday bulunamadı")

    skills = [n for n in (_skill_name(s) for s in ctx.get("skills", [])) if n]

    # İsimsiz (null name) node'lar bulk veride yaygın — sadece anlamlı bilgi
    # taşıyan satırları göster; tamamen boş "?" satırlarını ele.
    companies = []
    for c in ctx.get("companies", []):
        name = (c.get("name") or "").strip()
        role = (c.get("rol") or "").strip()
        if not name and role:      # şirket adı yok ama rol var → rolü başlık yap
            name, role = role, ""
        if name:
            companies.append({"name": name, "role": role})

    education = [
        {"degree": e.get("derece") or "", "institution": e.get("kurum") or "", "year": e.get("yil")}
        for e in ctx.get("education", [])
        if (e.get("derece") or e.get("kurum"))
    ]

    positions = []
    for p in ctx.get("positions", []):
        name = (p.get("name") or "").strip()
        company = (p.get("sirket") or "").strip()
        start, end = p.get("baslangic"), p.get("bitis")
        if name or company or start or end:
            positions.append({
                "name": name or "(isimsiz pozisyon)",
                "company": company,
                "start": start,
                "end": end,
            })

    certificates = [
        {"name": (c.get("name") or "").strip(), "year": c.get("yil")}
        for c in ctx.get("certificates", [])
        if (c.get("name") or "").strip() or c.get("yil")
    ]

    projects = []
    for p in ctx.get("projects", []):
        name = (p.get("name") or "").strip()
        desc = (p.get("aciklama") or "").strip()
        pskills = [s for s in (p.get("used_skills") or []) if s]
        if name or desc or pskills:
            projects.append({
                "name": name or (desc[:60] if desc else "(isimsiz proje)"),
                "description": "" if name == "" else desc,
                "skills": pskills,
            })

    return {
        "id": ctx.get("id"),
        "name": ctx.get("name") or ctx.get("id"),
        "status": "written",
        "skillCount": len(skills),
        "companyCount": len(companies),
        "skills": skills,
        "companies": companies,
        "education": education,
        "positions": positions,
        "certificates": certificates,
        "projects": projects,
    }
