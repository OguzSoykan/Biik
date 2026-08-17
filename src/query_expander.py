from __future__ import annotations

import json
import os

from openai import OpenAI

from src.config import get_chat_model

_EXPAND_PROMPT = """\
Bir HR arama sisteminde kullanıcı şu aday arama sorgusunu yazdı.
Sorguyu genişlet: ilgili teknik terimler, eş anlamlı pozisyon isimleri ve alt beceriler ekle.

Yalnızca JSON döndür:
{
  "expanded_terms": ["<terim 1>", "<terim 2>", ...],
  "related_positions": ["<pozisyon 1>", ...],
  "core_skills": ["<skill 1>", ...],
  "search_keywords": ["<anahtar terim 1>", ...]
}

Kural: gerçekten ilgili terimleri ekle, tahmin etme. Maksimum 10 öğe per liste.

"search_keywords" DİĞERLERİNDEN FARKLIDIR — bunlar veritabanında birebir kelime
araması için kullanılacak:
- Terimleri CV'de YAZILDIĞI GİBİ, yani İngilizce ve kanonik biçimde yaz
  ("Veri analizi" değil "Data Analysis"; "makine öğrenmesi" değil "Machine Learning").
- Yalnızca ARANABİLİR somut beceri/teknoloji/pozisyon adları koy: "Python", "SAP",
  "Kubernetes", "C++", "Backend Developer".
- Jenerik kelime KOYMA: "deneyim", "bilgi", "iyi", "kıdemli", "experience", "skills".
- Kısaltmayı ve açık hâlini birlikte ver: "ML" ve "Machine Learning" gibi.
- Sorguda geçmeyen ama zorunlu olan bir şeyi uydurma; en fazla 8 terim.
"""

_HYDE_PROMPT = """\
Bir HR uzmanısın. Aşağıdaki iş gereksinimini karşılayan ideal bir adayın özgeçmiş özetini yaz.
Gerçekçi, spesifik ol — somut beceriler, şirket tipleri, proje örnekleri kullan.
Sadece özgeçmiş metnini yaz, başka açıklama ekleme. Maksimum 150 kelime.
"""


class QueryExpander:
    """
    İki fallback stratejisi:
    - expand(): Sorguyu ilgili terimlerle genişletir (Query Expansion)
    - hyde(): Hipotetik CV özeti üretir (HyDE — Hypothetical Document Embedding)
    """

    def __init__(self, model: str | None = None):
        self.model = model or get_chat_model()
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    def expand(self, query: str) -> dict:
        """
        Sorguyu genişletir.
        Döner: {expanded_terms, related_positions, core_skills, search_keywords, all_terms}
        all_terms: orijinal query + tüm genişletilmiş terimler (tek string)
        search_keywords: kelime tabanlı (lexical) arama için İngilizce/kanonik terimler
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _EXPAND_PROMPT},
                    {"role": "user", "content": f"Sorgu: {query}"},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            data = json.loads(response.choices[0].message.content)
        except Exception:
            data = {"expanded_terms": [], "related_positions": [], "core_skills": []}

        data.setdefault("search_keywords", [])

        all_terms = [query] + data.get("expanded_terms", []) + data.get("core_skills", [])
        data["all_terms"] = " ".join(dict.fromkeys(all_terms))  # deduplicate, order preserved
        data["original_query"] = query
        return data

    def hyde(self, query: str) -> str:
        """
        Hipotetik CV özeti üretir — bu metni embed edip vektör aramasında kullan.
        Başarısızlıkta orijinal query'yi döner.
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _HYDE_PROMPT},
                    {"role": "user", "content": f"İş gereksinimi: {query}"},
                ],
                temperature=0.3,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            return query

    def decompose(self, query: str) -> list[str]:
        """
        Karmaşık sorguyu bağımsız alt sorgulara böler.
        Ör: "5 yıl Python, startup deneyimi olan ML mühendisi"
          → ["Python ML engineer 5 years experience", "startup company experience"]
        """
        prompt = (
            "Kullanıcı sorgusunu bağımsız arama alt-sorgularına böl. "
            "Her alt-sorgu ayrı bir kriteri temsil etmeli. "
            "Sadece JSON döndür: {\"subqueries\": [\"...\", \"...\"]}"
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Sorgu: {query}"},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            data = json.loads(response.choices[0].message.content)
            subqueries = data.get("subqueries", [])
            return subqueries if subqueries else [query]
        except Exception:
            return [query]
