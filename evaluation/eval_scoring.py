"""Skorlama kalite değerlendirmesi — SÖZCÜKSEL vs ANLAMSAL eşleşme.

Amaç: hibrit/LLM'e güvenmeden, deterministik skorlayıcının ilgili adayları
(gold) alakasızların (distractor) ÜZERİNE sıralayıp sıralamadığını objektif ölç.

Gold küme graph'tan türetilir (o skill'e SAHIP olan adaylar), distractor'lar da
o skill'e sahip OLMAYANLAR. Sonra deterministik skor ile:
  - similarity_fn KAPALI (mevcut salt sözcüksel davranış)
  - similarity_fn AÇIK  (embedding tabanlı anlamsal eşleşme)
karşılaştırılır. LLM anlatısı/fit KULLANILMAZ — sadece eşleşme motorunu ölçeriz.

Çalıştırma: python -m evaluation.eval_scoring
"""
from __future__ import annotations

import os
import random

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

from src.graph_retriever import GraphRetriever
from src.query_expander import QueryExpander
from src.scoring.deterministic import requirements_from_expansion, score_candidate
from src.scoring.semantic import build_similarity_fn

# (Türkçe sorgu, gold skill anahtarı) — bazıları bilerek TR sorgu / EN veri
EVAL_QUERIES = [
    ("Python geliştirici", "python"),
    ("makine öğrenmesi uzmanı", "machine learning"),
    ("Java yazılım mühendisi", "java"),
    ("veri analisti, SQL bilen", "sql"),
    ("React ile arayüz geliştiren", "react"),
    ("bulut / AWS deneyimi olan", "aws"),
]

POOL_PER_SIDE = 10  # gold + distractor sayısı (her biri)
random.seed(42)


def _ids_with_skill(session, kw: str, limit: int) -> list[str]:
    rows = session.run(
        "MATCH (a:Aday)-[:SAHIP]->(y:Yetenek) "
        "WHERE toLower(coalesce(y.name,'')) CONTAINS $kw "
        "RETURN DISTINCT a.id AS id LIMIT $lim",
        kw=kw, lim=limit,
    ).data()
    return [r["id"] for r in rows]


def _ids_without_skill(session, kw: str, limit: int) -> list[str]:
    rows = session.run(
        "MATCH (a:Aday) "
        "WHERE NOT EXISTS { MATCH (a)-[:SAHIP]->(y:Yetenek) "
        "WHERE toLower(coalesce(y.name,'')) CONTAINS $kw } "
        "RETURN a.id AS id LIMIT $lim",
        kw=kw, lim=limit * 5,
    ).data()
    ids = [r["id"] for r in rows]
    random.shuffle(ids)
    return ids[:limit]


def _rank_stats(scored: list[tuple[str, int, bool]]) -> dict:
    """scored: (id, score, is_gold) — skora göre azalan sıralı beklenir."""
    scored = sorted(scored, key=lambda x: x[1], reverse=True)
    n_gold = sum(1 for _, _, g in scored if g)
    if n_gold == 0:
        return {}
    # precision@n_gold: ilk n_gold içinde kaç gold
    top = scored[:n_gold]
    p_at_k = sum(1 for _, _, g in top if g) / n_gold
    # gold'ların ortalama sırası (1 tabanlı; düşük daha iyi)
    ranks = [i + 1 for i, (_, _, g) in enumerate(scored) if g]
    mean_rank = sum(ranks) / len(ranks)
    gold_scores = [s for _, s, g in scored if g]
    dist_scores = [s for _, s, g in scored if not g]
    return {
        "p_at_k": p_at_k,
        "mean_gold_rank": mean_rank,
        "gold_avg": sum(gold_scores) / len(gold_scores) if gold_scores else 0,
        "dist_avg": sum(dist_scores) / len(dist_scores) if dist_scores else 0,
    }


def main():
    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    driver = GraphDatabase.driver(uri)
    expander = QueryExpander()

    agg = {"off": [], "on": []}

    with driver.session() as session, GraphRetriever(driver=driver) as retriever:
        for query, kw in EVAL_QUERIES:
            gold_ids = _ids_with_skill(session, kw, POOL_PER_SIDE)
            dist_ids = _ids_without_skill(session, kw, POOL_PER_SIDE)
            if not gold_ids:
                print(f"[SKIP] '{query}' — gold yok ({kw})")
                continue

            pool = [(i, True) for i in gold_ids] + [(i, False) for i in dist_ids]
            contexts = {i: retriever.get_candidate_context(i) for i, _ in pool}
            contexts = {i: c for i, c in contexts.items() if c}

            req = requirements_from_expansion(query, expander.expand(query))

            # Anlamsal fonksiyonu havuz için bir kez kur
            texts = set(req.skills) | set(req.positions)
            for c in contexts.values():
                texts |= {s.get("name") for s in (c.get("skills") or []) if s.get("name")}
                texts |= {p.get("name") for p in (c.get("positions") or []) if p.get("name")}
            sim_fn = build_similarity_fn(texts)

            for mode, fn in (("off", None), ("on", sim_fn)):
                scored = []
                for i, is_gold in pool:
                    ctx = contexts.get(i)
                    if not ctx:
                        continue
                    s = score_candidate(req, ctx, similarity_fn=fn)["score"]
                    scored.append((i, s, is_gold))
                st = _rank_stats(scored)
                if st:
                    agg[mode].append(st)
                    if mode == "on":
                        prev = agg["off"][-1]
                        print(
                            f"{query:34} | P@k {prev['p_at_k']:.2f}->{st['p_at_k']:.2f} "
                            f"| gold_avg {prev['gold_avg']:.0f}->{st['gold_avg']:.0f} "
                            f"| dist_avg {prev['dist_avg']:.0f}->{st['dist_avg']:.0f} "
                            f"| gold_rank {prev['mean_gold_rank']:.1f}->{st['mean_gold_rank']:.1f}"
                        )

    driver.close()

    def avg(key, mode):
        vals = [d[key] for d in agg[mode]]
        return sum(vals) / len(vals) if vals else 0

    print("\n==== ORTALAMA (tüm sorgular) ====")
    print(f"{'metrik':16} {'LEXICAL':>10} {'SEMANTIC':>10}")
    for key, label in [
        ("p_at_k", "precision@k"),
        ("gold_avg", "gold avg score"),
        ("dist_avg", "distractor avg"),
        ("mean_gold_rank", "gold mean rank"),
    ]:
        print(f"{label:16} {avg(key,'off'):>10.2f} {avg(key,'on'):>10.2f}")
    print("\nIdeal: precision@k UP, gold avg UP, distractor avg DOWN (or flat), gold mean rank DOWN")


if __name__ == "__main__":
    main()
