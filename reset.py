"""
Tüm işlenmiş verileri temizler ve yeniden işlemeye hazırlar:
  1. output/*.json ve output/*.written silinir
  2. Memgraph'taki CV bilgi grafı silinir — kullanıcının Ilan (aday listesi)
     düğümleri KORUNUR, çünkü bunlar yeniden işlemeyle üretilmez
  3. Vector index'ler drop edilir (MemgraphWriter.__init__ yeniden oluşturacak)

Çalıştırma:
  python reset.py
  python reprocess_all.py      (yeniden işle)
  curl -X POST http://localhost:8000/reindex   (Node2Vec)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = Path("output")


def clean_output_dir():
    files = list(OUTPUT_DIR.glob("*_graph.json")) + list(OUTPUT_DIR.glob("*.written"))
    if not files:
        print("[output] Silinecek dosya yok.")
        return
    for f in files:
        f.unlink()
    print(f"[output] {len(files)} dosya silindi.")


def clean_memgraph():
    from neo4j import GraphDatabase
    from src.labels import ALL_NODE_LABELS, SYSTEM_NODE_LABELS, VECTOR_INDEX_LABELS

    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    user = os.getenv("MEMGRAPH_USER", "")
    password = os.getenv("MEMGRAPH_PASSWORD", "")
    auth = (user, password) if user else None

    print(f"[memgraph] Bağlanıyor: {uri}")
    driver = GraphDatabase.driver(uri, auth=auth)

    with driver.session() as session:
        # CV bilgi grafını sil — ama KULLANICI VERİSİNİ (Ilan listeleri) koru.
        # Bu düğümler extraction şemasının dışındadır ve yeniden işlemeyle
        # üretilmezler; silinirlerse kullanıcının ilanları ve notları kaybolur.
        kept = session.run(
            "MATCH (n) WHERE any(l IN labels(n) WHERE l IN $keep) RETURN count(n) AS c",
            keep=list(SYSTEM_NODE_LABELS),
        ).single()["c"]

        session.run(
            "MATCH (n) WHERE NOT any(l IN labels(n) WHERE l IN $keep) DETACH DELETE n",
            keep=list(SYSTEM_NODE_LABELS),
        )
        print("[memgraph] CV bilgi grafı silindi.")
        if kept:
            print(f"[memgraph] Korunan kullanıcı verisi: {kept} {'/'.join(SYSTEM_NODE_LABELS)} düğümü")
            print("[memgraph] (İlanlardaki aday bağları yeniden işlemeden sonra "
                  "aday ID'leri aynı kaldığı için geçerliliğini korur.)")

        # Vector index'leri drop et
        for label in VECTOR_INDEX_LABELS:
            idx_name = f"idx_{label.lower()}_embedding"
            try:
                session.run("CALL vector_search.drop_index($name)", name=idx_name)
                print(f"[memgraph] Index drop edildi: {idx_name}")
            except Exception as e:
                print(f"[memgraph] Index drop atlandı ({idx_name}): {e}")

        # ID index'leri de drop et
        for label in ALL_NODE_LABELS:
            try:
                session.run(f"DROP INDEX ON :{label}(id);")
                print(f"[memgraph] ID index drop edildi: {label}")
            except Exception as e:
                print(f"[memgraph] ID index drop atlandı ({label}): {e}")

    driver.close()
    print("[memgraph] Temizleme tamamlandı.")


if __name__ == "__main__":
    print("=" * 50)
    print("BiIK — Tam Reset")
    print("=" * 50)

    print("\n[1/2] output/ dizini temizleniyor...")
    clean_output_dir()

    print("\n[2/2] Memgraph temizleniyor...")
    try:
        clean_memgraph()
    except Exception as e:
        print(f"[HATA] Memgraph temizlenemedi: {e}")
        print("       Memgraph çalışıyor mu? docker-compose up -d memgraph")
        sys.exit(1)

    print("\n" + "=" * 50)
    print("Reset tamamlandı. Şimdi çalıştır:")
    print("  python reprocess_all.py")
    print("  # Bittikten sonra:")
    print("  curl -X POST http://localhost:8000/reindex")
    print("=" * 50)
