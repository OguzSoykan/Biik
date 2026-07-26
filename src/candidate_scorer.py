from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

from src.query_expander import QueryExpander
from src.scoring.deterministic import (
    Requirements,
    requirements_from_expansion,
    score_candidate,
)

_MODEL = "gpt-4o-mini"

_NARRATIVE_PROMPT = """\
Sen bir kıdemli İK uzmanısın. Aşağıda bir iş gereksinimi, bir aday profili ve
adayın DETERMİNİSTİK skor dökümü (graph kanıtlarına dayalı) var.

Puanı SEN VERMEYECEKSİN — puan zaten hesaplandı. Senin görevin sadece anlatı:
- "ozet": adayın durumu ve en güçlü yönleri, 1-2 cümle. Skor dökümündeki
  kanıtlara dayan; kriter eksikliği varsa 1 cümleyle belirt.
- "guclu_yonler": kanıtlarla desteklenen maddeler
- "eksikler": skor dökümünde zayıf/eksik görünen maddeler. "unverified"
  listesindeki notları buraya aynen taşı.
- "oneri": "evet" / "hayır" / "belki"

Yanıtını SADECE şu JSON formatında ver:
{"ozet": "...", "guclu_yonler": ["..."], "eksikler": ["..."], "oneri": "..."}
"""


class CandidateScorer:
    """
    Hibrit skorlayıcı:
    - Skor (0-100): src/scoring/deterministic.py — tekrarlanabilir, graph kanıtlı
    - Anlatı (ozet/guclu_yonler/eksikler/oneri): LLM — skor'a dokunamaz
    LLM hatasında skor yine döner, anlatı alanları boş kalır.
    """

    def __init__(self, model: str = _MODEL, expander: QueryExpander | None = None):
        self.model = model
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        self._expander = expander

    def _get_expander(self) -> QueryExpander:
        if self._expander is None:
            self._expander = QueryExpander()
        return self._expander

    def _requirements(self, query: str) -> Requirements:
        try:
            expansion = self._get_expander().expand(query)
        except Exception:
            expansion = {}
        return requirements_from_expansion(query, expansion)

    # ------------------------------------------------------------------
    # Skorlama
    # ------------------------------------------------------------------

    def score(
        self,
        query: str,
        candidate_context: dict[str, Any],
        requirements: Requirements | None = None,
    ) -> dict[str, Any]:
        """
        Tek bir adayı puanlar.
        Döner: {id, name, score, breakdown, evidence, unverified,
                ozet, guclu_yonler, eksikler, oneri}
        """
        req = requirements or self._requirements(query)
        det = score_candidate(req, candidate_context)
        narrative = self._narrative(query, candidate_context, det)

        return {
            "id": candidate_context.get("id"),
            "name": candidate_context.get("name"),
            "score": det["score"],
            "breakdown": det["breakdown"],
            "evidence": det["evidence"],
            "unverified": det["unverified"],
            **narrative,
        }

    def score_many(
        self,
        query: str,
        candidate_contexts: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Birden fazla adayı puanlar, score'a göre azalan sırada döner.
        Gereksinim çıkarımı (LLM'li expansion) sorgu başına 1 kez yapılır.
        """
        req = self._requirements(query)
        results = [self.score(query, ctx, requirements=req) for ctx in candidate_contexts]
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        return results

    # ------------------------------------------------------------------
    # LLM anlatısı — skora dokunamaz
    # ------------------------------------------------------------------

    def _narrative(
        self, query: str, ctx: dict[str, Any], det: dict[str, Any]
    ) -> dict[str, Any]:
        profile_text = self._format_profile(ctx)
        det_text = json.dumps(
            {k: det[k] for k in ("score", "breakdown", "evidence", "unverified")},
            ensure_ascii=False,
        )
        user_message = (
            f"İş gereksinimi:\n{query}\n\n"
            f"Aday profili:\n{profile_text}\n\n"
            f"Deterministik skor dökümü:\n{det_text}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _NARRATIVE_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            raw = json.loads(response.choices[0].message.content)
            return {
                "ozet": str(raw.get("ozet", "")),
                "guclu_yonler": list(raw.get("guclu_yonler", [])),
                "eksikler": list(raw.get("eksikler", [])),
                "oneri": str(raw.get("oneri", "belki")),
            }
        except Exception as e:
            return {
                "ozet": f"(Anlatı üretilemedi: {e})",
                "guclu_yonler": [],
                "eksikler": list(det.get("unverified", [])),
                "oneri": "belki",
            }

    # ------------------------------------------------------------------
    # Bağlam formatlama — LLM'e okunabilir metin
    # ------------------------------------------------------------------

    @staticmethod
    def _format_profile(ctx: dict[str, Any]) -> str:
        lines = [f"Ad: {ctx.get('name', '?')}"]

        skills = ctx.get("skills", [])
        if skills:
            skill_parts = []
            for s in skills:
                part = s.get("name", "")
                if s.get("seviye"):
                    part += f" ({s['seviye']})"
                if s.get("sure_yil"):
                    part += f" {s['sure_yil']} yıl"
                skill_parts.append(part)
            lines.append(f"Beceriler: {', '.join(skill_parts)}")

        companies = ctx.get("companies", [])
        if companies:
            parts = []
            for c in companies:
                part = c.get("name", "?")
                if c.get("rol"):
                    part += f" ({c['rol']})"
                if c.get("baslangic") or c.get("bitis"):
                    part += f" {c.get('baslangic', '?')}–{c.get('bitis', 'halen')}"
                parts.append(part)
            lines.append(f"Çalıştığı şirketler: {', '.join(parts)}")

        positions = ctx.get("positions", [])
        if positions:
            parts = []
            for p in positions:
                part = p.get("name", "?")
                if p.get("sirket"):
                    part += f" @ {p['sirket']}"
                if p.get("required_skills"):
                    part += f" [{', '.join(p['required_skills'])}]"
                parts.append(part)
            lines.append(f"Pozisyonlar: {', '.join(parts)}")

        education = ctx.get("education", [])
        if education:
            parts = []
            for e in education:
                part = e.get("derece", "?")
                if e.get("kurum"):
                    part += f" — {e['kurum']}"
                if e.get("yil"):
                    part += f" ({e['yil']})"
                parts.append(part)
            lines.append(f"Eğitim: {', '.join(parts)}")

        certs = ctx.get("certificates", [])
        if certs:
            parts = []
            for c in certs:
                part = c.get("name", "?")
                if c.get("proven_skills"):
                    part += f" [{', '.join(c['proven_skills'])}]"
                parts.append(part)
            lines.append(f"Sertifikalar: {', '.join(parts)}")

        projects = ctx.get("projects", [])
        if projects:
            parts = []
            for p in projects:
                part = p.get("name", "?")
                if p.get("aciklama"):
                    part += f": {p['aciklama'][:80]}"
                if p.get("used_skills"):
                    part += f" [{', '.join(p['used_skills'])}]"
                parts.append(part)
            lines.append(f"Projeler: {'; '.join(parts)}")

        return "\n".join(lines)
