from __future__ import annotations

import os
from typing import Any

from neo4j import GraphDatabase

from src.labels import (
    NODE_ADAY,
    REL_CALISTI,
    REL_EGITIM_KAZANDIRDI,
    REL_KULLANDI,
    REL_MEZUN,
    REL_POZISYON_GEREKTIRIYOR,
    REL_POZISYON_SIRKET,
    REL_POZISYONUNDA,
    REL_PROJEDE_YER_ALDI,
    REL_SAHIP,
    REL_SERTIFIKA_KANITLAR,
    REL_TAMAMLADI,
)

_DEFAULT_URI = "bolt://localhost:7687"


class GraphRetriever:
    """
    Memgraph'ta bir Aday node'u merkez alarak 2-hop subgraph çeker.
    Çıktı, LLM scorer'a bağlam olarak verilecek yapılandırılmış dict'tir.
    """

    def __init__(self, driver=None):
        if driver is not None:
            self._driver = driver
            self._owns_driver = False
        else:
            uri = os.getenv("MEMGRAPH_URI", _DEFAULT_URI)
            user = os.getenv("MEMGRAPH_USER", "")
            password = os.getenv("MEMGRAPH_PASSWORD", "")
            auth = (user, password) if user else None
            self._driver = GraphDatabase.driver(uri, auth=auth)
            self._owns_driver = True

    def close(self):
        if self._owns_driver:
            self._driver.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ------------------------------------------------------------------
    # Ana metot: bir Aday'ın tam profilini çek
    # ------------------------------------------------------------------

    def get_candidate_context(self, aday_id: str) -> dict[str, Any] | None:
        """
        Aday node'u + tüm 1-hop komşuları + seçili 2-hop bağlantıları döner.
        Bulunamazsa None döner.
        """
        with self._driver.session() as session:
            # Aday var mı?
            aday_result = session.run(
                "MATCH (a:Aday {id: $id}) RETURN a.id AS id, a.name AS name",
                id=aday_id,
            ).single()
            if not aday_result:
                return None

            context: dict[str, Any] = {
                "id": aday_result["id"],
                "name": aday_result["name"],
                "skills": [],
                "positions": [],
                "companies": [],
                "education": [],
                "certificates": [],
                "projects": [],
            }

            # Skills (SAHIP)
            rows = session.run(
                f"""
                MATCH (a:Aday {{id: $id}})-[r:{REL_SAHIP}]->(y:Yetenek)
                RETURN y.id AS id, y.name AS name,
                       r.seviye AS seviye, r.sure_yil AS sure_yil
                """,
                id=aday_id,
            )
            context["skills"] = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "seviye": r["seviye"],
                    "sure_yil": r["sure_yil"],
                }
                for r in rows
            ]

            # Positions (POZISYONUNDA) + her pozisyonun gerektirdiği skill'ler
            rows = session.run(
                f"""
                MATCH (a:Aday {{id: $id}})-[r:{REL_POZISYONUNDA}]->(p:Pozisyon)
                OPTIONAL MATCH (p)-[:{REL_POZISYON_GEREKTIRIYOR}]->(y:Yetenek)
                OPTIONAL MATCH (p)-[:{REL_POZISYON_SIRKET}]->(s:Sirket)
                RETURN p.id AS id, p.name AS name,
                       r.baslangic AS baslangic, r.bitis AS bitis,
                       collect(DISTINCT y.name) AS required_skills,
                       s.name AS sirket_name
                """,
                id=aday_id,
            )
            context["positions"] = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "baslangic": r["baslangic"],
                    "bitis": r["bitis"],
                    "required_skills": [s for s in r["required_skills"] if s],
                    "sirket": r["sirket_name"],
                }
                for r in rows
            ]

            # Companies (CALISTI)
            rows = session.run(
                f"""
                MATCH (a:Aday {{id: $id}})-[r:{REL_CALISTI}]->(s:Sirket)
                RETURN s.id AS id, s.name AS name,
                       r.rol AS rol, r.baslangic AS baslangic, r.bitis AS bitis
                """,
                id=aday_id,
            )
            context["companies"] = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "rol": r["rol"],
                    "baslangic": r["baslangic"],
                    "bitis": r["bitis"],
                }
                for r in rows
            ]

            # Education (MEZUN) + kazandırdığı skill'ler
            rows = session.run(
                f"""
                MATCH (a:Aday {{id: $id}})-[r:{REL_MEZUN}]->(e:Egitim)
                OPTIONAL MATCH (e)-[:{REL_EGITIM_KAZANDIRDI}]->(y:Yetenek)
                RETURN e.id AS id, e.derece AS derece, e.kurum AS kurum, e.yil AS yil,
                       r.mezuniyet_yili AS mezuniyet_yili,
                       collect(DISTINCT y.name) AS learned_skills
                """,
                id=aday_id,
            )
            context["education"] = [
                {
                    "id": r["id"],
                    "derece": r["derece"],
                    "kurum": r["kurum"],
                    "yil": r["yil"] or r["mezuniyet_yili"],
                    "learned_skills": [s for s in r["learned_skills"] if s],
                }
                for r in rows
            ]

            # Certificates (TAMAMLADI) + kanıtladığı skill'ler
            rows = session.run(
                f"""
                MATCH (a:Aday {{id: $id}})-[r:{REL_TAMAMLADI}]->(c:Sertifika)
                OPTIONAL MATCH (c)-[:{REL_SERTIFIKA_KANITLAR}]->(y:Yetenek)
                RETURN c.id AS id, c.name AS name, r.yil AS yil,
                       collect(DISTINCT y.name) AS proven_skills
                """,
                id=aday_id,
            )
            context["certificates"] = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "yil": r["yil"],
                    "proven_skills": [s for s in r["proven_skills"] if s],
                }
                for r in rows
            ]

            # Projects (PROJEDE_YER_ALDI) + kullanılan skill'ler + şirket
            rows = session.run(
                f"""
                MATCH (a:Aday {{id: $id}})-[r:{REL_PROJEDE_YER_ALDI}]->(p:Proje)
                OPTIONAL MATCH (p)-[:{REL_KULLANDI}]->(y:Yetenek)
                OPTIONAL MATCH (p)-[:{REL_CALISTI}]->(s:Sirket)
                RETURN p.id AS id, p.name AS name, p.aciklama AS aciklama,
                       r.rol AS rol,
                       collect(DISTINCT y.name) AS used_skills,
                       s.name AS sirket_name
                """,
                id=aday_id,
            )
            context["projects"] = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "aciklama": r["aciklama"],
                    "rol": r["rol"],
                    "used_skills": [s for s in r["used_skills"] if s],
                    "sirket": r["sirket_name"],
                }
                for r in rows
            ]

            # GraphRAG: bir adayın efektif skill kümesi yalnızca SAHIP değildir.
            # Projede KULLANDI, eğitimde EGITIM_KAZANDIRDI, sertifikada
            # SERTIFIKA_KANITLAR ile kanıtlanan skill'ler de adayındır. Bazı CV'ler
            # skill'i doğrudan adaya (SAHIP) bağlamaz — sadece projeye bağlar; bunları
            # dahil etmezsek aday "skillsiz" görünür. Skorlama bunları da görsün.
            self._augment_skills(context)

            return context

    @staticmethod
    def _augment_skills(context: dict[str, Any]) -> None:
        """SAHIP dışı yollarla kanıtlanan skill'leri context['skills']'e ekler
        (isim bazında tekilleştirir; kaynak 'source' alanında tutulur)."""
        seen = {(s.get("name") or "").strip().lower() for s in context["skills"] if s.get("name")}

        def add(name: str, source: str) -> None:
            key = (name or "").strip().lower()
            if key and key not in seen:
                seen.add(key)
                context["skills"].append(
                    {"id": None, "name": name, "seviye": None, "sure_yil": None, "source": source}
                )

        for p in context.get("projects", []):
            for name in p.get("used_skills", []):
                add(name, "proje")
        for e in context.get("education", []):
            for name in e.get("learned_skills", []):
                add(name, "egitim")
        for c in context.get("certificates", []):
            for name in c.get("proven_skills", []):
                add(name, "sertifika")

    # ------------------------------------------------------------------
    # Vektör arama sonucundan birden fazla aday'ı toplu çek
    # ------------------------------------------------------------------

    def get_candidates_from_hits(
        self,
        hit_node_ids: list[str],
        max_candidates: int = 20,
    ) -> list[dict[str, Any]]:
        """
        Vector search hit'lerinden ilgili Aday ID'lerini bulur,
        her biri için get_candidate_context çağırır.
        """
        if not hit_node_ids:
            return []

        with self._driver.session() as session:
            result = session.run(
                """
                UNWIND $ids AS node_id
                MATCH (n {id: node_id})
                MATCH (aday:Aday)-[*1..2]-(n)
                RETURN DISTINCT aday.id AS aday_id
                LIMIT $limit
                """,
                ids=hit_node_ids,
                limit=max_candidates,
            )
            aday_ids = [r["aday_id"] for r in result if r["aday_id"]]

        contexts = []
        for aday_id in aday_ids:
            ctx = self.get_candidate_context(aday_id)
            if ctx:
                contexts.append(ctx)
        return contexts
