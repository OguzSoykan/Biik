"""Beceri (Yetenek) normalizasyonu — analiz ve uygulama.

Sorun: aynı beceri grafta parçalanmış duruyor.
  Excel (91) + MS Excel (69) + Microsoft Excel (47) + Advance excel (10)
  → "Excel bilen" sorgusu adayların yalnızca bir kısmını bulabiliyor.

Tasarım ilkesi — YALNIZCA kanıtlanabilir aynılık birleştirilir:
Substring veya bulanık (fuzzy) eşleşme KULLANILMAZ. Her ad deterministik
kurallarla "kanonik biçime" indirilir ve SADECE kanonik biçimleri BİREBİR
eşit olanlar gruplanır. Bunun sonucu olarak:
  - "Excel" ↔ "Excellent computer skills" asla eşleşmez (kanonikleri farklı)
  - "Java" ↔ "JavaScript" asla eşleşmez ("javascript" ≠ "java")
  - "SQL" ↔ "MySQL" ↔ "NoSQL" ayrı kalır (ayırt edici ön ek korunur)
Ek güvenlik olarak ayırt edici token listesi (KEEP_TOKENS) hiçbir zaman
kırpılmaz ve gruplar bu tokenlara göre ayrıştırılır.

Kullanım:
  python -m scripts.skill_normalization                 # analiz (salt okunur)
  python -m scripts.skill_normalization --apply         # onaylanan planı uygular
  python -m scripts.skill_normalization --rollback      # yedekten geri alır
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

PLAN_PATH = Path("scripts/skill_merge_plan.json")
BACKUP_PATH = Path("scripts/skill_merge_backup.json")

# Bir grubun birleştirilmesi için kanonik hedefin en az bu kadar adayı olmalı.
# Uzun kuyruk (tek adaylık serbest metinler) bilinçli olarak dışarıda bırakılır.
MIN_TARGET_CANDIDATES = 3

# Kırpılabilecek niteleyiciler — beceriyi DEĞİŞTİRMEYEN sözcükler.
_STRIP_PREFIXES = (
    "ms ", "m.s. ", "microsoft ", "advance ", "advanced ", "basic ", "core ",
    "good ", "strong ", "working knowledge of ", "knowledge of ", "hands on ",
    "hands-on ", "proficient in ", "expert in ", "expertise in ",
)
_STRIP_SUFFIXES = (
    " programming", " programing", " language", " languages",
    " tool", " tools", " software", " framework", " library",
    " skills", " skill", " knowledge",
)
# NOT: " development" ve " developer" bilinçli olarak KIRPILMIYOR —
# "Training Development" ≠ "Training", "Web Development" ≠ "Web".

# Kanonik biçimi tek kelimeye indirilen bileşik teknoloji adları.
# "PowerPoint" ↔ "Power Point" gibi yalnızca boşlukla ayrılan yazımlar için.
_COMPOUND_ALIASES = {
    "powerpoint": "powerpoint", "power point": "powerpoint",
    "sharepoint": "sharepoint", "share point": "sharepoint",
    "javascript": "javascript", "java script": "javascript",
    "nodejs": "nodejs", "node js": "nodejs", "node.js": "nodejs",
    "database": "database", "data base": "database",
    "autocad": "autocad", "auto cad": "autocad",
}

# Kanonik biçimi bunlardan biri olan gruplar ANLAM AÇISINDAN fazla genel;
# birleştirme önerilir ama "gözden geçir" olarak işaretlenir.
_GENERIC_KEYS = {
    "computer", "training", "management", "software", "technology", "office",
    "windows", "internet", "programming", "development", "design", "analysis",
}

# ASLA kırpılmayan / grupları AYIRAN ayırt edici tokenlar.
# Bunlar bir addan silinirse tamamen başka bir teknoloji olur.
KEEP_TOKENS = {
    "javascript", "js", "java",
    "mysql", "nosql", "postgresql", "postgres", "plsql", "sql",
    "c++", "c#", "csharp", "objective-c",
    "react", "reactjs", "reactive",
    "node", "nodejs",
    ".net", "asp.net", "vb.net",
    "html", "html5", "css", "css3",
    "python", "python2", "python3",
}

# Sonda duran sürüm/versiyon kalıpları (kırpılır)
_VERSION_TAIL = re.compile(
    r"[\s\-_/]*(?:"
    r"v?\d+(?:\.\d+)*"                    # 3, 3.5, 6.0, 2008
    r"|r\d+(?:/\d+)?"                     # r3, r/3
    r"|\d{4}"                             # 2008, 2013
    r"|ecc\s*\d+(?:\.\d+)*"               # ecc 6.0
    r")\s*$",
    re.IGNORECASE,
)


def canonical(name: str) -> str:
    """Bir beceri adını karşılaştırma anahtarına indirir.

    Yalnızca anlamı değiştirmeyen süsleri atar. Ayırt edici tokenlar korunur.
    Boş string dönerse ad normalize edilemez (gruplamaya alınmaz).
    """
    s = (name or "").strip().lower()
    if not s:
        return ""

    # noktalama ve fazla boşluk sadeleştirme ( +, #, ., / korunur: c++, c#, .net )
    s = re.sub(r"[(),;:\[\]{}!?\"']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    # sondaki sürüm etiketlerini at (tekrarlı: "sql server 2008 r2")
    for _ in range(2):
        s2 = _VERSION_TAIL.sub("", s).strip()
        if s2 == s or not s2:
            break
        s = s2

    # niteleyici ön/son ekleri at — ama ayırt edici token'a dokunma
    changed = True
    while changed:
        changed = False
        for p in _STRIP_PREFIXES:
            if s.startswith(p) and len(s) > len(p) + 1:
                cand = s[len(p):].strip()
                if cand and cand not in ("", "-"):
                    s, changed = cand, True
                    break
        for suf in _STRIP_SUFFIXES:
            if s.endswith(suf) and len(s) > len(suf) + 1:
                cand = s[: -len(suf)].strip()
                if cand:
                    s, changed = cand, True
                    break

    # bileşik teknoloji adları: "power point" → "powerpoint"
    if s in _COMPOUND_ALIASES:
        return _COMPOUND_ALIASES[s]

    # "java script" ↔ "javascript" gibi ayrık yazımları eşitle
    collapsed = s.replace(" ", "")
    if collapsed in KEEP_TOKENS or collapsed in _COMPOUND_ALIASES:
        return _COMPOUND_ALIASES.get(collapsed, collapsed)

    return s


def _distinguishing(name: str) -> frozenset[str]:
    """Addaki ayırt edici tokenlar. İki ad farklı ayırt edici taşıyorsa
    (ör. biri 'java' diğeri 'javascript') asla birleştirilmez."""
    collapsed = (name or "").lower().replace(" ", "")
    # Boşluksuz hâli bilinen bir teknolojiyse kimlik odur: "Java Script" =
    # "JavaScript" (ikisi de {'javascript'}), ama "Java" ayrı kalır ({'java'}).
    if collapsed in KEEP_TOKENS:
        return frozenset({collapsed})
    toks = set(re.split(r"[\s/\-_]+", (name or "").lower()))
    return frozenset(t for t in toks if t in KEEP_TOKENS)


def fetch_skills(session) -> list[dict]:
    """Her beceri: id, name, kaç adayda geçiyor, embedding var mı."""
    q = """
    MATCH (y:Yetenek)
    OPTIONAL MATCH (a:Aday)-[:SAHIP]->(y)
    WITH y, count(DISTINCT a) AS direct
    OPTIONAL MATCH (a2:Aday)-[:PROJEDE_YER_ALDI]->(:Proje)-[:KULLANDI]->(y)
    WITH y, direct, count(DISTINCT a2) AS via_proj
    RETURN y.id AS id, y.name AS name, direct + via_proj AS candidates,
           y.embedding IS NOT NULL AS has_embedding
    """
    return [dict(r) for r in session.run(q)]


def build_plan(skills: list[dict]) -> tuple[list[dict], list[dict]]:
    """Kanonik biçime göre gruplar; birleştirme planı ve reddedilenleri döner."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for s in skills:
        if not s.get("name"):
            continue
        key = canonical(s["name"])
        if not key:
            continue
        # Ayırt edici tokenlar anahtara dahil → java/javascript ayrı gruplarda kalır
        groups[(key, _distinguishing(s["name"]))].append(s)

    plan, rejected = [], []
    for (key, _tokens), members in groups.items():
        if len(members) < 2:
            continue
        # Hedef seçimi: embedding'i OLAN, adı kanonik biçime en yakın (en temiz)
        # ve en çok adaya sahip düğüm. Böylece birleşik düğümün adı "windows 7"
        # gibi yanıltıcı bir sürüm etiketi olmaz.
        def target_rank(m: dict) -> tuple:
            name = (m["name"] or "").strip()
            return (
                0 if m["has_embedding"] else 1,        # embedding'i olan önce
                1 if re.search(r"\d", name) else 0,    # sürüm no içerenler SONA
                                                       # ("windows 7" birleşik düğüme ad olmasın)
                # Özensiz yazım cezası: tamamı küçük harf, ya da tamamı büyük harf
                # AMA uzun (yani kısaltma değil). "SQL", "AWS", "SAP", "HTML"
                # doğal olarak büyük harftir ve cezalandırılmamalı — aksi hâlde
                # hedef olarak 'Microsoft SQL'(2) gibi zayıf bir düğüm seçilir.
                1 if (name.islower() or (name.isupper() and len(name) > 5)) else 0,
                -m["candidates"],                      # sonra en yaygın olan
                len(name),
            )

        members.sort(key=target_rank)
        target = members[0]
        sources = members[1:]
        gained = sum(m["candidates"] for m in sources)

        # Risk seviyesi
        names_l = {(m["name"] or "").strip().lower() for m in members}
        if len(names_l) == 1:
            tier, tier_label = 1, "aynı ad (yalnızca yinelenen düğüm)"
        elif key in _GENERIC_KEYS:
            tier, tier_label = 3, "kanonik biçim çok genel — gözden geçir"
        elif all(n == key or n.replace(" ", "") == key for n in names_l):
            tier, tier_label = 1, "yalnızca büyük/küçük harf veya boşluk farkı"
        else:
            tier, tier_label = 2, "niteleyici/sürüm farkı (MS, Microsoft, Core, sürüm no)"

        record = {
            "canonical_key": key,
            "tier": tier,
            "tier_label": tier_label,
            "target": {"id": target["id"], "name": target["name"],
                       "candidates": target["candidates"],
                       "has_embedding": target["has_embedding"]},
            "sources": [{"id": m["id"], "name": m["name"], "candidates": m["candidates"]}
                        for m in sources],
            "candidates_gained": gained,
        }

        # Aday sayısı eşiği YALNIZCA yorum gerektiren gruplar için geçerli.
        # Seviye 1 birebir aynı ad demektir ("TCP/IP" ← "TCP/IP"); orada
        # yorum yoktur, eşik uygulamak 544 grubu boşuna dışarıda bırakıyordu.
        if tier != 1 and target["candidates"] < MIN_TARGET_CANDIDATES:
            record["reason"] = f"hedef {target['candidates']} adayda (<{MIN_TARGET_CANDIDATES}) — uzun kuyruk"
            rejected.append(record)
        elif tier != 1 and not target["has_embedding"]:
            record["reason"] = "hedefin embedding'i yok — birleştirme vektör aramasını bozar"
            rejected.append(record)
        else:
            plan.append(record)

    plan.sort(key=lambda r: -r["candidates_gained"])
    rejected.sort(key=lambda r: -r["candidates_gained"])
    return plan, rejected


def analyze() -> None:
    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    driver = GraphDatabase.driver(uri)
    with driver.session() as session:
        skills = fetch_skills(session)
    driver.close()

    plan, rejected = build_plan(skills)

    print(f"Toplam beceri düğümü            : {len(skills)}")
    print(f"Eşik/embedding nedeniyle atlanan : {len(rejected)} grup")
    print()
    print("RİSK SEVİYESİNE GÖRE ÖZET")
    print("-" * 78)
    for tier in (1, 2, 3):
        rows = [r for r in plan if r["tier"] == tier]
        if not rows:
            continue
        label = rows[0]["tier_label"] if tier != 3 else "kanonik biçim çok genel"
        print(f"  Seviye {tier} ({label}):")
        print(f"      {len(rows):4} grup | {sum(len(r['sources']) for r in rows):5} düğüm silinir"
              f" | +{sum(r['candidates_gained'] for r in rows):5} aday bağı")

    for tier, title in ((1, "SEVİYE 1 — sıfır risk (aynı ad / sadece harf-boşluk farkı)"),
                        (2, "SEVİYE 2 — niteleyici ve sürüm farkı"),
                        (3, "SEVİYE 3 — GÖZDEN GEÇİR (çok genel kanonik biçim)")):
        rows = [r for r in plan if r["tier"] == tier]
        if not rows:
            continue
        print()
        print(title)
        print("-" * 78)
        for r in rows[:12]:
            t = r["target"]
            srcs = ", ".join(f"{s['name']!r}({s['candidates']})" for s in r["sources"][:4])
            more = f" +{len(r['sources'])-4} daha" if len(r["sources"]) > 4 else ""
            print(f"  {t['name']!r}({t['candidates']})  ←  {srcs}{more}   [+{r['candidates_gained']}]")
        if len(rows) > 12:
            print(f"  ... ve {len(rows)-12} grup daha (tam liste JSON'da)")

    PLAN_PATH.parent.mkdir(exist_ok=True)
    PLAN_PATH.write_text(
        json.dumps({"plan": plan, "rejected": rejected}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print()
    print(f"Tam plan yazıldı: {PLAN_PATH}  (hiçbir değişiklik YAPILMADI)")
    print("Uygulamak için:  python -m scripts.skill_normalization --apply")


# ---------------------------------------------------------------------------
# 2.2 Yedek  +  2.3 Uygulama
# ---------------------------------------------------------------------------

# Bir beceri düğümüne gelen TÜM kenar tipleri (hepsi taşınmalı, yoksa veri kaybı olur)
_INCOMING_RELS = (
    "SAHIP",                    # Aday -> Yetenek
    "KULLANDI",                 # Proje -> Yetenek
    "SERTIFIKA_KANITLAR",       # Sertifika -> Yetenek
    "EGITIM_KAZANDIRDI",        # Egitim -> Yetenek
    "POZISYON_GEREKTIRIYOR",    # Pozisyon -> Yetenek
)


def _backup_sources(session, source_ids: list[str]) -> dict:
    """Silinecek düğümleri ve onlara gelen tüm kenarları diske yazılacak biçimde toplar.

    Embedding'ler BİLEREK yedeklenmez (837 düğüm × 3072 boyut ≈ 50 MB). Geri
    alma sonrası `POST /reindex-embeddings` NULL embedding'li düğümleri doldurur.
    """
    nodes = session.run(
        "MATCH (y:Yetenek) WHERE y.id IN $ids "
        "RETURN y.id AS id, y.name AS name",
        ids=source_ids,
    ).data()

    edges = []
    for rel in _INCOMING_RELS:
        rows = session.run(
            f"MATCH (n)-[r:{rel}]->(y:Yetenek) WHERE y.id IN $ids "
            f"RETURN n.id AS from_id, y.id AS to_id, properties(r) AS props",
            ids=source_ids,
        ).data()
        for row in rows:
            edges.append({"rel": rel, **row})

    return {"nodes": nodes, "edges": edges}


def _merge_group(tx, target_id: str, source_ids: list[str]) -> dict:
    """Bir grubu birleştirir: kenarları hedefe taşır, kaynak düğümleri siler.

    MERGE kullanıldığı için aynı (kaynak, hedef) çifti zaten varsa kenar
    çoğaltılmaz — işlem yeniden çalıştırılabilir (idempotent).
    """
    moved = 0
    for rel in _INCOMING_RELS:
        res = tx.run(
            f"""
            MATCH (n)-[r:{rel}]->(old:Yetenek)
            WHERE old.id IN $sources
            MATCH (target:Yetenek {{id: $target}})
            MERGE (n)-[nr:{rel}]->(target)
            SET nr += properties(r)
            DELETE r
            RETURN count(*) AS moved
            """,
            sources=source_ids, target=target_id,
        ).single()
        moved += (res["moved"] if res else 0)

    res = tx.run(
        "MATCH (old:Yetenek) WHERE old.id IN $sources DETACH DELETE old "
        "RETURN count(*) AS deleted",
        sources=source_ids,
    ).single()
    return {"moved": moved, "deleted": res["deleted"] if res else 0}


def apply_plan(tiers: set[int]) -> None:
    if not PLAN_PATH.exists():
        raise SystemExit(f"Plan bulunamadı: {PLAN_PATH} — önce analiz çalıştır.")

    data = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    groups = [g for g in data["plan"] if g["tier"] in tiers]
    if not groups:
        raise SystemExit(f"Seçilen seviyelerde ({sorted(tiers)}) grup yok.")

    source_ids = [s["id"] for g in groups for s in g["sources"]]
    print(f"Uygulanacak: seviye {sorted(tiers)} | {len(groups)} grup | "
          f"{len(source_ids)} düğüm silinecek")

    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    driver = GraphDatabase.driver(uri)

    with driver.session() as session:
        print("Yedek alınıyor...")
        backup = _backup_sources(session, source_ids)
        BACKUP_PATH.write_text(
            json.dumps({"tiers": sorted(tiers), **backup}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        size_mb = BACKUP_PATH.stat().st_size / 1_048_576
        print(f"  {BACKUP_PATH} yazıldı — {len(backup['nodes'])} düğüm, "
              f"{len(backup['edges'])} kenar ({size_mb:.1f} MB)")

        total_moved = total_deleted = 0
        for i, g in enumerate(groups, start=1):
            ids = [s["id"] for s in g["sources"]]
            r = session.execute_write(_merge_group, g["target"]["id"], ids)
            total_moved += r["moved"]
            total_deleted += r["deleted"]
            if i % 100 == 0 or i == len(groups):
                print(f"  {i}/{len(groups)} grup işlendi")

    driver.close()
    print()
    print(f"TAMAM: {total_moved} kenar taşındı, {total_deleted} düğüm silindi")
    print(f"Geri almak için: python -m scripts.skill_normalization --rollback")


def rollback() -> None:
    if not BACKUP_PATH.exists():
        raise SystemExit(f"Yedek bulunamadı: {BACKUP_PATH}")
    data = json.loads(BACKUP_PATH.read_text(encoding="utf-8"))

    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    driver = GraphDatabase.driver(uri)
    with driver.session() as session:
        session.run(
            "UNWIND $nodes AS n MERGE (y:Yetenek {id: n.id}) SET y.name = n.name",
            nodes=data["nodes"],
        )
        by_rel: dict[str, list] = defaultdict(list)
        for e in data["edges"]:
            by_rel[e["rel"]].append(e)
        for rel, rows in by_rel.items():
            session.run(
                f"""
                UNWIND $rows AS row
                MATCH (n {{id: row.from_id}}), (y:Yetenek {{id: row.to_id}})
                MERGE (n)-[r:{rel}]->(y)
                SET r += row.props
                """,
                rows=rows,
            )
    driver.close()
    print(f"Geri alındı: {len(data['nodes'])} düğüm, {len(data['edges'])} kenar")
    print("Embedding'ler için: POST /reindex-embeddings (NULL olanları doldurur)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="planı uygula (önce yedek alır)")
    ap.add_argument("--tiers", default="1,2", help="uygulanacak seviyeler (ör. 1,2)")
    ap.add_argument("--rollback", action="store_true", help="yedekten geri al")
    args = ap.parse_args()

    if args.rollback:
        rollback()
    elif args.apply:
        apply_plan({int(t) for t in args.tiers.split(",") if t.strip()})
    else:
        analyze()


if __name__ == "__main__":
    main()
