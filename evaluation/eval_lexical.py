"""Kelime tabanlı ikinci kaynağın katkısını ölçer.

Cevaplanan sorular:
1. Kelime araması vektörün BULMADIĞI aday getiriyor mu, kaç tane?
2. Bu adaylar puanlamada vektörden gelenleri GEÇİYOR mu?
3. İlk 5'e kaç tanesi giriyor — yani sonucu gerçekten değiştiriyor mu?
4. Getirdiği adaylar DOĞRU mu (sorgudaki terimi gerçekten taşıyor mu)?

Puanlama gerçek scorer ile yapılır (rubrik kısıtlı toplu LLM çağrısı), böylece
ölçüm canlı davranışı yansıtır. Sorgu başına 1 expand + 1 puanlama çağrısı.

Çalıştırma: python -m evaluation.eval_lexical
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

from src.agent.tools import _hybrid_candidates
from src.candidate_scorer import CandidateScorer
from src.graph_retriever import GraphRetriever

# Kısa/ayırt edici teknik terimler bilerek dahil: vektörün zayıf olduğu yer.
EVAL_QUERIES = [
    "Python ve machine learning deneyimi olan backend developer",
    "SAP deneyimi olan danışman",
    "Kubernetes ve Docker bilen DevOps mühendisi",
    "React ve Node.js bilen full-stack developer",
    "AWS sertifikası olan bulut mimarı",
    "veri bilimi ve istatistik geçmişi olan analist",
]


def _fmt(n: float) -> str:
    return f"{n:.1f}"


def main() -> None:
    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    driver = GraphDatabase.driver(uri)
    scorer = CandidateScorer()

    totals = {
        "lexical_only": 0, "vector": 0, "both": 0,
        "lex_in_top5": 0, "queries": 0,
        "lex_scores": [], "vec_scores": [], "lex_correct": 0, "lex_checked": 0,
    }

    for query in EVAL_QUERIES:
        print("=" * 78)
        print(f"SORGU: {query}")

        pool = _hybrid_candidates(query, driver, top_k=25)
        cands = pool["candidates"]
        src = pool["sources"]
        by_id = {c["id"]: c for c in cands}

        print(f"  anahtar terimler : {src['keywords']}")
        print(f"  havuz            : vektör {src['vector']} | ikisi {src['both']} "
              f"| SADECE kelime {src['lexical']}  (toplam {len(cands)})")

        if not cands:
            print("  havuz boş, atlanıyor")
            continue

        # Gerçek profillerle gerçek scorer
        with GraphRetriever(driver=driver) as retriever:
            contexts = [
                ctx for c in cands
                if (ctx := retriever.get_candidate_context(c["id"]))
            ]
        scored = scorer.score_many(query, contexts)

        # Kaynak bazında ayrıştır
        lex, vec = [], []
        for s in scored:
            source = by_id.get(s["id"], {}).get("source", "vector")
            (lex if source == "lexical" else vec).append(s)

        top5_ids = {s["id"] for s in scored[:5]}
        lex_in_top5 = [s for s in lex if s["id"] in top5_ids]

        def avg(rows):
            return sum(r["score"] for r in rows) / len(rows) if rows else 0.0

        print(f"  ortalama puan    : vektör/ikisi {_fmt(avg(vec))} | "
              f"sadece kelime {_fmt(avg(lex))}")
        print(f"  ilk 5'te kelime  : {len(lex_in_top5)} aday "
              f"{[s['name'][:22] for s in lex_in_top5]}")

        # En iyi kelime adayı, en iyi vektör adayını geçti mi?
        if lex and vec:
            best_lex, best_vec = max(s["score"] for s in lex), max(s["score"] for s in vec)
            verdict = "GEÇTİ" if best_lex > best_vec else ("eşit" if best_lex == best_vec else "geçemedi")
            print(f"  en iyi karşılaştırma: kelime {best_lex} vs vektör {best_vec} → {verdict}")

        # Doğruluk: kelimeyle gelen aday, eşleştiği terimi gerçekten taşıyor mu?
        for s in lex:
            terms = by_id[s["id"]].get("matched_terms") or []
            totals["lex_checked"] += 1
            if terms:
                totals["lex_correct"] += 1
        if lex:
            ornek = lex[0]
            print(f"  örnek kelime adayı: {ornek['name'][:28]} puan={ornek['score']} "
                  f"terimler={by_id[ornek['id']].get('matched_terms')}")

        totals["lexical_only"] += src["lexical"]
        totals["vector"] += src["vector"]
        totals["both"] += src["both"]
        totals["lex_in_top5"] += len(lex_in_top5)
        totals["lex_scores"] += [s["score"] for s in lex]
        totals["vec_scores"] += [s["score"] for s in vec]
        totals["queries"] += 1

    driver.close()

    print("=" * 78)
    print("ÖZET")
    q = max(1, totals["queries"])
    print(f"  sorgu sayısı                        : {totals['queries']}")
    print(f"  vektörün bulduğu (toplam)           : {totals['vector'] + totals['both']}")
    print(f"  ikisinin birlikte bulduğu           : {totals['both']}")
    print(f"  SADECE kelimenin bulduğu (yeni)     : {totals['lexical_only']} "
          f"(sorgu başına {totals['lexical_only']/q:.1f})")
    print(f"  kelime adaylarının ilk 5'e girişi   : {totals['lex_in_top5']} "
          f"(sorgu başına {totals['lex_in_top5']/q:.1f})")
    ls, vs = totals["lex_scores"], totals["vec_scores"]
    print(f"  ortalama puan: vektör {_fmt(sum(vs)/len(vs)) if vs else '-'} | "
          f"sadece kelime {_fmt(sum(ls)/len(ls)) if ls else '-'}")
    if ls:
        print(f"  kelime adaylarının en yükseği       : {max(ls)}")
        print(f"  eşleşen terim taşıma oranı (doğruluk): "
              f"{totals['lex_correct']}/{totals['lex_checked']}")
    print()
    print("Yorum: 'SADECE kelimenin bulduğu' sayı yüksek ve bunların ilk 5'e girişi")
    print("varsa kelime kaynağı gerçek katkı sağlıyor. İlk 5'e hiç giremiyor ve")
    print("ortalama puanı çok düşükse, kaynak yalnızca gürültü ekliyor demektir.")


if __name__ == "__main__":
    main()
