"""Retrieval kalitesi ölçümü — deterministik ground truth ile A/B karşılaştırma.

Neyi ölçer: retrieval'ın (LLM puanlamasından ÖNCE) ilgili adayları havuza alıp
üste taşıyıp taşımadığını. LLM puanı ölçüme HİÇ girmez, bu yüzden sonuçlar
puanlayıcının çalıştırmalar arası oynamasından etkilenmez.

Ground truth nasıl kurulur (döngüsellikten kaçınma):
Her sorgu bir veya birden çok KAVRAMA bağlanır; her kavramın graftaki karşılığı
elle derlenmiş desen listesiyle tanımlanır ve bu liste sorgunun kelimelerinden
DAHA GENİŞtir. Örnek: "machine learning" kavramı `tensorflow`, `pytorch`,
`scikit`, `deep learning`, `neural network` desenlerini de içerir. Yalnızca
"TensorFlow" yazan bir aday gold sayılır, ama kelime tabanlı retriever onu
ancak LLM tesadüfen "TensorFlow" terimini üretirse bulur. Böylece gold küme
kelime eşleşmesine avantaj sağlamaz.

Çok kavramlı sorgularda gold = kavramların KESİŞİMİ ("Python VE ML").

Karşılaştırılan üç yapılandırma (havuz boyutu eşitlenerek):
  A. yalnız vektör, 20 aday
  B. yalnız vektör, 30 aday      <- C ile aynı havuz boyutu
  C. vektör 20 + kelime 10 = 30  <- mevcut hibrit
B ve C aynı boyutta olduğu için "10 slotu kelimeye vermek, daha fazla vektör
sonucuna vermekten iyi mi?" sorusu dürüstçe cevaplanır.

Anahtar terimler diske cache'lenir (`evaluation/.keyword_cache.json`), böylece
tekrar çalıştırmalar aynı girdiyle karşılaştırılabilir olur.

Çalıştırma: python -m evaluation.eval_retrieval
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

from src.agent import tools as agent_tools
from src.agent.tools import _multi_term_hits, _relevance_ranked_candidates, rrf_fuse
from src.lexical_search import lexical_search_candidates
from src.query_expander import QueryExpander

CACHE_PATH = Path("evaluation/.keyword_cache.json")

# Kavram → graftaki karşılığı olan desenler (sorgu kelimelerinden daha geniş)
CONCEPTS: dict[str, list[str]] = {
    "python": ["python"],
    "ml": ["machine learning", "deep learning", "neural network", "scikit",
           "tensorflow", "pytorch", "keras", "computer vision", "nlp"],
    "sap": ["sap"],
    "devops": ["kubernetes", "docker", "k8s", "container", "ci/cd", "jenkins",
               "terraform", "ansible"],
    "frontend_js": ["react", "node.js", "nodejs", "node js", "javascript",
                    "java script", "angular", "vue"],
    "aws": ["aws", "amazon web"],
    "data_science": ["data science", "data analy", "statistic", "tableau",
                     "power bi", "data mining"],
    "java": ["java"],
}

# Sorgu → gerekli kavramlar (hepsi karşılanmalı: kesişim)
EVAL_SET: list[tuple[str, list[str]]] = [
    ("Python ve machine learning deneyimi olan backend developer", ["python", "ml"]),
    ("SAP deneyimi olan danışman", ["sap"]),
    ("Kubernetes ve Docker bilen DevOps mühendisi", ["devops"]),
    ("React ve Node.js bilen full-stack developer", ["frontend_js"]),
    ("AWS deneyimi olan bulut mimarı", ["aws"]),
    ("veri bilimi ve istatistik geçmişi olan analist", ["data_science"]),
    ("Java yazılım mühendisi", ["java"]),
    ("makine öğrenmesi projeleri yapmış veri bilimci", ["ml", "data_science"]),
]

VECTOR_LIMIT = 20
LEXICAL_LIMIT = 10
POOL_PER_LABEL = 25


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

def gold_for_concept(session, concept: str) -> set[str]:
    """Bir kavramı karşılayan aday ID'leri. SAHIP ve proje→KULLANDI yolları dahil
    (skill augmentation'la tutarlı olsun diye)."""
    pats = CONCEPTS[concept]
    where = " OR ".join(f"toLower(coalesce(y.name,'')) CONTAINS $p{i}" for i in range(len(pats)))
    params = {f"p{i}": p for i, p in enumerate(pats)}
    q = f"""
    MATCH (a:Aday)-[:SAHIP]->(y:Yetenek) WHERE {where}
    RETURN DISTINCT a.id AS id
    UNION
    MATCH (a:Aday)-[:PROJEDE_YER_ALDI]->(:Proje)-[:KULLANDI]->(y:Yetenek) WHERE {where}
    RETURN DISTINCT a.id AS id
    """
    return {r["id"] for r in session.run(q, **params)}


def gold_set(session, concepts: list[str]) -> set[str]:
    sets = [gold_for_concept(session, c) for c in concepts]
    out = sets[0]
    for s in sets[1:]:
        out &= s          # kesişim: tüm kavramları karşılayanlar
    return out


# ---------------------------------------------------------------------------
# Metrikler
# ---------------------------------------------------------------------------

def precision_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    top = ranked[:k]
    return sum(1 for i in top if i in gold) / k if top else 0.0


def mrr(ranked: list[str], gold: set[str]) -> float:
    for pos, cid in enumerate(ranked, start=1):
        if cid in gold:
            return 1.0 / pos
    return 0.0


def ndcg_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    dcg = sum((1.0 if cid in gold else 0.0) / math.log2(pos + 1)
              for pos, cid in enumerate(ranked[:k], start=1))
    ideal_n = min(k, len(gold))
    idcg = sum(1.0 / math.log2(pos + 1) for pos in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


# ---------------------------------------------------------------------------
# Yapılandırmalar
# ---------------------------------------------------------------------------

def _load_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


class _CachedExpander:
    """Sorgu genişletmesini diskteki cache'ten okur — ölçümü DETERMİNİSTİK yapar.

    Gerekli çünkü `_multi_term_hits` her çağrıda `expand()` (LLM) çalıştırıyor ve
    üretilen eş anlamlılar çalıştırmalar arası değişiyordu; bu da birleştirme
    öncesi/sonrası karşılaştırmayı geçersiz kılıyordu. Cache boşsa bir kez
    gerçek çağrı yapılır ve diske yazılır.
    """

    def __init__(self, cache: dict):
        self._cache = cache
        self._real: QueryExpander | None = None

    def expand(self, query: str) -> dict:
        if query not in self._cache:
            if self._real is None:
                self._real = QueryExpander()
            self._cache[query] = self._real.expand(query)
        return self._cache[query]

    def hyde(self, query: str) -> str:            # harness hyde kullanmıyor
        return query


def run_configs(query: str, driver, cache: dict) -> dict[str, list[str]]:
    """Her yapılandırma için sıralı aday ID listeleri döner."""
    expansion = cache_expander.expand(query)
    keywords = expansion.get("search_keywords") or []

    hits = _multi_term_hits(query, driver, POOL_PER_LABEL)

    with driver.session() as session:
        vec20 = _relevance_ranked_candidates(session, hits, limit=VECTOR_LIMIT)
        vec30 = _relevance_ranked_candidates(session, hits, limit=VECTOR_LIMIT + LEXICAL_LIMIT)
        lex = lexical_search_candidates(keywords, session, limit=LEXICAL_LIMIT)

    vec20_ids = [c["id"] for c in vec20]
    seen = set(vec20_ids)
    lex_new = [c["id"] for c in lex if c["id"] not in seen][:LEXICAL_LIMIT]

    # D: RRF ile iç içe sıralama (canlı sistemin yaptığı)
    fused = rrf_fuse(vec20, lex, limit=VECTOR_LIMIT + LEXICAL_LIMIT)

    return {
        "A_vector20": vec20_ids,
        "B_vector30": [c["id"] for c in vec30],
        "C_appended30": vec20_ids + lex_new,
        "D_rrf_fused30": [c["id"] for c in fused],
        "_lex_new": lex_new,
    }


cache_expander: "_CachedExpander" = None  # main() içinde kurulur


def main() -> None:
    global cache_expander
    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    driver = GraphDatabase.driver(uri)
    cache = _load_cache()

    # Vektör yolundaki expand() çağrısı da cache'ten okusun — böylece TÜM ölçüm
    # deterministik olur ve tekrar çalıştırmalar LLM çağrısı yapmaz.
    cache_expander = _CachedExpander(cache)
    agent_tools._expander = cache_expander

    configs = ["A_vector20", "B_vector30", "C_appended30", "D_rrf_fused30"]
    agg = {c: {"p5": [], "p10": [], "mrr": [], "ndcg10": [], "gold_in_pool": []}
           for c in configs}
    lex_gold_total = 0

    with driver.session() as gsession:
        for query, concepts in EVAL_SET:
            gold = gold_set(gsession, concepts)
            print("=" * 78)
            print(f"SORGU: {query}")
            print(f"  kavramlar: {concepts} | gold küme: {len(gold)} aday")
            if not gold:
                print("  gold boş, atlanıyor")
                continue

            ranked = run_configs(query, driver, cache)
            lex_new = ranked.pop("_lex_new")
            lex_gold = sum(1 for i in lex_new if i in gold)
            lex_gold_total += lex_gold

            for name in configs:
                ids = ranked[name]
                p5 = precision_at_k(ids, gold, 5)
                p10 = precision_at_k(ids, gold, 10)
                m = mrr(ids, gold)
                n10 = ndcg_at_k(ids, gold, 10)
                gp = sum(1 for i in ids if i in gold)
                agg[name]["p5"].append(p5)
                agg[name]["p10"].append(p10)
                agg[name]["mrr"].append(m)
                agg[name]["ndcg10"].append(n10)
                agg[name]["gold_in_pool"].append(gp)
                print(f"  {name:12} P@5 {p5:.2f} | P@10 {p10:.2f} | MRR {m:.2f} "
                      f"| NDCG@10 {n10:.2f} | havuzda gold {gp}")
            print(f"  kelimenin EKLEDİĞİ {len(lex_new)} adayın {lex_gold} tanesi gold")

    driver.close()
    _save_cache(cache)

    def mean(name, key):
        v = agg[name][key]
        return sum(v) / len(v) if v else 0.0

    print("=" * 78)
    print("ÖZET (tüm sorguların ortalaması)")
    print(f"{'yapılandırma':14} {'P@5':>6} {'P@10':>7} {'MRR':>7} {'NDCG@10':>9} {'havuzda gold':>13}")
    for name in configs:
        print(f"{name:14} {mean(name,'p5'):>6.3f} {mean(name,'p10'):>7.3f} "
              f"{mean(name,'mrr'):>7.3f} {mean(name,'ndcg10'):>9.3f} "
              f"{mean(name,'gold_in_pool'):>13.1f}")
    print()
    print(f"Kelime kaynağının havuza EKLEDİĞİ gold aday (toplam): {lex_gold_total}")
    print()
    print("Nasıl okunmalı:")
    print("  A vs B : havuzu 20'den 30'a çıkarmak tek başına ne kazandırıyor")
    print("  B vs C : aynı 30 slotta, 10 slotu KELİMEye vermek daha fazla vektör")
    print("           sonucundan iyi mi")
    print("  C vs D : kelime adaylarını sona EKLEMEK mi, RRF ile İÇ İÇE sıralamak mı")
    print("           daha iyi (asıl soru bu; C sona ekler, D yarıştırır)")


if __name__ == "__main__":
    main()
