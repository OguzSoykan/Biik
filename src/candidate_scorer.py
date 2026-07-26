from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI

_MODEL = "gpt-4o-mini"
_SCORE_PROMPT = """\
Sen bir kıdemli İK uzmanısın. Aşağıdaki iş gereksinimini ve aday profilini incele.

Adayı şu kriterlere göre değerlendir:
1. Teknik beceri uyumu (gerekli skill'ler var mı, ne kadar deneyimli?)
2. Pozisyon ve sektör deneyimi (benzer rolde çalışmış mı?)
3. Proje deneyimi (gereksinimle örtüşen projeler var mı?)
4. Eğitim ve sertifikalar (ek değer katıyor mu?)

KRİTİK KURAL:
- Eğer iş gereksinimi minimum deneyim süresi içeriyorsa (örn. "2 yıl", "5 yıl") ve adayın CV'sinde bu süre açıkça geçmiyorsa,
  eksikler listesine "Minimum X yıl deneyim kriteri CV'de doğrulanamadı" yaz.
- Her aday için mutlaka bir puan ver. Kriterleri karşılamayan adaylar daha düşük puan alır ama yine de değerlendirilir.
- "ozet" alanında adayın gerçek durumunu kısaca belirt (kriter eksikliği varsa bunu 1 cümleyle say).

Yanıtını SADECE aşağıdaki JSON formatında ver, başka hiçbir şey yazma:
{
  "score": <0-100 arası tamsayı>,
  "ozet": "<adayın durumu ve en güçlü yönleri — 1-2 cümle>",
  "guclu_yonler": ["<madde 1>", "<madde 2>", ...],
  "eksikler": ["<eksik 1>", "<eksik 2>"],
  "oneri": "<evet/hayır/belki>"
}
"""


class CandidateScorer:
    """
    GraphRetriever'dan gelen aday bağlamını Groq LLM ile puanlar.
    """

    def __init__(self, model: str = _MODEL):
        self.model = model
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    def score(
        self,
        query: str,
        candidate_context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Tek bir adayı query'e göre puanlar.
        Döner: {id, name, score, ozet, guclu_yonler, eksikler, oneri}
        """
        profile_text = self._format_profile(candidate_context)
        user_message = f"İş gereksinimi:\n{query}\n\nAday profili:\n{profile_text}"

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _SCORE_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content
            result = json.loads(raw)
        except Exception as e:
            result = {
                "score": 0,
                "ozet": f"Değerlendirme hatası: {e}",
                "guclu_yonler": [],
                "eksikler": [],
                "oneri": "belki",
            }

        return {
            "id": candidate_context.get("id"),
            "name": candidate_context.get("name"),
            **result,
        }

    def score_many(
        self,
        query: str,
        candidate_contexts: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Birden fazla adayı puanlar, score'a göre azalan sırada döner.
        """
        results = []
        for ctx in candidate_contexts:
            scored = self.score(query, ctx)
            results.append(scored)
        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        return results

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
