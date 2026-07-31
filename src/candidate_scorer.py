from __future__ import annotations

import json
import os
import random
from typing import Any

from openai import OpenAI

from src.config import get_chat_model

# Deterministik puanlama KALDIRILDI — puanı tamamen LLM veriyor.
# _total_experience_years yalnızca LLM'e "hesaplanmış deneyim" gerçeğini vermek
# için kullanılıyor (LLM tarih aritmetiğinde zayıf); bu bir puan değil, bir veri.
from src.scoring.deterministic import _total_experience_years

_RUBRIC = """\
PUANLAMA KURALLARI:
1. Önce sorguda açıkça istenen kriterleri belirle (beceri, deneyim yılı, eğitim,
   pozisyon, sektör vb.). Yalnızca bunları değerlendir.
2. Puan, adayın İSTENEN kriterleri ne kadar karşıladığını yansıtır:
   - İstenen TÜM kriterler açıkça karşılanıyorsa: 90-100.
   - Sorgu tek bir kriter istiyorsa (ör. "MEF mezunu") ve aday onu karşılıyorsa: 100.
   - Kriterlerin bir kısmı karşılanıyorsa: orantılı 40-85.
   - Ana/zorunlu kriter karşılanmıyorsa: 40 altı.
3. Sorguda İSTENMEYEN hiçbir şey için ceza verme, puanı düşürme — görmezden gel.
   (Ör. sadece "MEF mezunu" arandıysa, adayın deneyimi az/çok diye puanı değiştirme.)
4. İstenen kriterleri EŞİT derecede karşılayan adaylara AYNI puanı vermek
   normaldir — yapay fark üretme; aralarındaki seçimi kullanıcı yapar.
5. Profilde olmayan bir bilgiyi UYDURMA. İstenen bir kriter profilde görünmüyorsa
   "karşılanmadı" say; istenmeyen bir şey eksikse görmezden gel.
6. Tüm 0-100 aralığını kullan; herkese benzer/orta puan verme, adayları birbirinden ayır.
"""

_SCORE_PROMPT = f"""\
Sen kıdemli bir İK uzmanısın. Sana bir aday arama SORGUSU ve bir ADAY PROFİLİ
verilecek. Adayı, SADECE sorguda AÇIKÇA istenen kriterlere göre 0-100 puanla.

{_RUBRIC}
Yanıtı SADECE şu JSON ile ver:
{{"puan": <0-100 tamsayı>,
 "ozet": "<1-2 cümle: bu puanı neden verdin, hangi istenen kriter karşılandı/eksik>",
 "guclu_yonler": ["<istenen kritere dair somut güçlü nokta>", ...],
 "eksikler": ["<istenen ama profilde karşılanmayan kriter>", ...]}}
"""

_BATCH_PROMPT = f"""\
Sen kıdemli bir İK uzmanısın. Sana bir aday arama SORGUSU ve NUMARALI aday
profilleri verilecek. Görevin: TÜM adayları önce oku ve KARŞILAŞTIR, sonra her
birini SADECE sorguda açıkça istenen kriterlere göre 0-100 puanla.

{_RUBRIC}
KARŞILAŞTIRMA KURALLARI:
- Puanlamadan önce TÜM profilleri oku; sıralamadaki yeri puanı ETKİLEMESİN
  (ilk verilen aday avantajlı değildir).
- Kriterleri EŞİT derecede karşılayan adaylara AYNI puanı vermek serbesttir —
  yapay fark üretme; son seçimi kullanıcı yapar. Yalnızca kanıtlarda GERÇEK bir
  fark varsa puanları ayır.

Yanıtı SADECE şu JSON ile ver (her aday için, verilen "no" ile):
{{"adaylar": [
  {{"no": <aday no>,
    "puan": <0-100 tamsayı>,
    "ozet": "<1-2 cümle: bu puanı neden verdin>",
    "guclu_yonler": ["..."],
    "eksikler": ["..."]}},
  ...
]}}
"""


def _oneri_from_score(score: int) -> str:
    """Rozet/öneri final skorla tutarlı olsun — çelişkili 'uygun değil' engellenir."""
    if score >= 65:
        return "evet"
    if score >= 40:
        return "belki"
    return "hayır"


class CandidateScorer:
    """
    Saf LLM skorlayıcı. Puanı (0-100) ve anlatıyı (ozet/guclu_yonler/eksikler)
    tek bir LLM çağrısı üretir. Deterministik/hibrit puanlama YOK.

    Not: LLM yalnızca kendisine VERİLEN adayları görür — retrieval'ın getirdiği
    alt küme (tüm 3k değil). Puan kalitesi hem bu prompt'a hem retrieval'a bağlıdır.
    """

    def __init__(self, model: str | None = None):
        self.model = model or get_chat_model()
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # ------------------------------------------------------------------
    # Skorlama
    # ------------------------------------------------------------------

    def score(self, query: str, candidate_context: dict[str, Any]) -> dict[str, Any]:
        """Tek adayı puanlar. Döner: {id, name, score, oneri, ozet, guclu_yonler, eksikler}."""
        profile = self._format_profile(candidate_context)
        user_message = f"SORGU:\n{query}\n\nADAY PROFİLİ:\n{profile}"
        puan, narrative = self._llm_score(user_message)

        return {
            "id": candidate_context.get("id"),
            "name": candidate_context.get("name"),
            "score": puan,
            "oneri": _oneri_from_score(puan),
            **narrative,
        }

    def score_many(
        self,
        query: str,
        candidate_contexts: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        TÜM adayları TEK bir karşılaştırmalı LLM çağrısıyla puanlar (hızlı ve
        eşitlik kırıcı: model adayları yan yana görüp ayrıştırır). Toplu çağrı
        başarısız olursa aday başına tek tek puanlamaya düşer.
        Puana göre azalan sırada döner.
        """
        contexts = [c for c in candidate_contexts if c]
        if not contexts:
            return []
        if len(contexts) == 1:
            return [self.score(query, contexts[0])]

        # Position bias'ı azaltmak için adaylar rastgele sırayla sunulur.
        order = list(range(len(contexts)))
        random.Random(hash(query) & 0xFFFF).shuffle(order)

        blocks = []
        for no, idx in enumerate(order, start=1):
            blocks.append(f"--- ADAY {no} ---\n{self._format_profile(contexts[idx])}")
        user_message = f"SORGU:\n{query}\n\n" + "\n\n".join(blocks)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _BATCH_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            raw = json.loads(response.choices[0].message.content)
            by_no: dict[int, dict] = {}
            for item in raw.get("adaylar", []):
                try:
                    by_no[int(item.get("no"))] = item
                except (TypeError, ValueError):
                    continue

            results = []
            for no, idx in enumerate(order, start=1):
                ctx = contexts[idx]
                item = by_no.get(no)
                if item is None:
                    # Toplu yanıtta atlanan aday → tek başına puanla
                    results.append(self.score(query, ctx))
                    continue
                try:
                    puan = max(0, min(100, int(round(float(item.get("puan"))))))
                except (TypeError, ValueError):
                    puan = 0
                results.append({
                    "id": ctx.get("id"),
                    "name": ctx.get("name"),
                    "score": puan,
                    "oneri": _oneri_from_score(puan),
                    "ozet": str(item.get("ozet", "")),
                    "guclu_yonler": list(item.get("guclu_yonler", [])),
                    "eksikler": list(item.get("eksikler", [])),
                })
        except Exception as e:
            print(f"  [WARN] toplu puanlama başarısız ({e}) — tek tek puanlanıyor")
            results = [self.score(query, ctx) for ctx in contexts]

        results.sort(key=lambda x: x.get("score", 0), reverse=True)
        return results

    # ------------------------------------------------------------------
    # LLM çağrısı
    # ------------------------------------------------------------------

    def _llm_score(self, user_message: str) -> tuple[int, dict[str, Any]]:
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
            raw = json.loads(response.choices[0].message.content)
            try:
                puan = max(0, min(100, int(round(float(raw.get("puan"))))))
            except (TypeError, ValueError):
                puan = 0
            narrative = {
                "ozet": str(raw.get("ozet", "")),
                "guclu_yonler": list(raw.get("guclu_yonler", [])),
                "eksikler": list(raw.get("eksikler", [])),
            }
            return puan, narrative
        except Exception as e:
            return 0, {
                "ozet": f"(Puanlanamadı: {e})",
                "guclu_yonler": [],
                "eksikler": [],
            }

    # ------------------------------------------------------------------
    # Bağlam formatlama — LLM'e okunabilir profil
    # ------------------------------------------------------------------

    @staticmethod
    def _format_profile(ctx: dict[str, Any]) -> str:
        lines = [f"Ad: {ctx.get('name') or '?'}"]

        yrs = None
        try:
            yrs = _total_experience_years(ctx)
        except Exception:
            yrs = None
        if yrs is not None:
            if yrs < 1:
                lines.append("Hesaplanan toplam iş deneyimi: 1 yıldan az")
            else:
                lines.append(f"Hesaplanan toplam iş deneyimi: ~{yrs:.0f} yıl")

        skills = ctx.get("skills", [])
        if skills:
            parts = []
            for s in skills:
                name = s.get("name") or ""
                if not name:
                    continue
                # kaynak: proje/eğitim/sertifika ile kanıtlanmışsa etiketle
                if s.get("source"):
                    name += f" [{s['source']}]"
                parts.append(name)
            if parts:
                lines.append(f"Beceriler: {', '.join(parts)}")

        companies = ctx.get("companies", [])
        if companies:
            parts = []
            for c in companies:
                p = c.get("name") or "?"
                if c.get("rol"):
                    p += f" ({c['rol']})"
                if c.get("baslangic") or c.get("bitis"):
                    p += f" {c.get('baslangic') or '?'}–{c.get('bitis') or 'halen'}"
                parts.append(p)
            lines.append(f"Çalıştığı şirketler: {', '.join(parts)}")

        positions = ctx.get("positions", [])
        if positions:
            parts = []
            for p_ in positions:
                p = p_.get("name") or "?"
                if p_.get("sirket"):
                    p += f" @ {p_['sirket']}"
                parts.append(p)
            lines.append(f"Pozisyonlar: {', '.join(parts)}")

        education = ctx.get("education", [])
        if education:
            parts = []
            for e in education:
                p = e.get("derece") or "?"
                if e.get("kurum"):
                    p += f" — {e['kurum']}"
                if e.get("yil"):
                    p += f" ({e['yil']})"
                parts.append(p)
            lines.append(f"Eğitim: {', '.join(parts)}")

        certs = ctx.get("certificates", [])
        if certs:
            names = [c.get("name") or "?" for c in certs]
            lines.append(f"Sertifikalar: {', '.join(names)}")

        projects = ctx.get("projects", [])
        if projects:
            parts = []
            for pr in projects:
                p = pr.get("name") or "?"
                if pr.get("used_skills"):
                    p += f" [{', '.join(pr['used_skills'][:6])}]"
                parts.append(p)
            lines.append(f"Projeler: {'; '.join(parts)}")

        return "\n".join(lines)
