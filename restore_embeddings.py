"""
output/*.json dosyalarındaki 3072-dim text embedding'leri Memgraph'a geri yazar.
Node2Vec'in üzerine yazdığı embedding'leri düzeltmek için kullanılır.

Çalıştırma: python restore_embeddings.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

OUTPUT_DIR = Path("output")
_DEFAULT_URI = "bolt://localhost:7687"


def main():
    uri = os.getenv("MEMGRAPH_URI", _DEFAULT_URI)
    user = os.getenv("MEMGRAPH_USER", "")
    password = os.getenv("MEMGRAPH_PASSWORD", "")
    auth = (user, password) if user else None
    driver = GraphDatabase.driver(uri, auth=auth)

    graph_files = sorted(OUTPUT_DIR.glob("*_graph.json"))
    total_nodes = 0
    updated = 0

    for f in graph_files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[SKIP] {f.name}: {e}")
            continue

        entities = data.get("entities", [])
        embeds = [
            {"id": e["id"], "embedding": e["properties"]["embedding"]}
            for e in entities
            if "embedding" in e.get("properties", {})
            and len(e["properties"]["embedding"]) == 3072
        ]

        if not embeds:
            continue

        total_nodes += len(embeds)

        with driver.session() as session:
            session.run(
                "UNWIND $nodes AS n "
                "MATCH (node {id: n.id}) "
                "SET node.embedding = n.embedding",
                nodes=embeds,
            )
            updated += len(embeds)

        print(f"[OK] {f.name}: {len(embeds)} node embedding geri yüklendi")

    driver.close()
    print(f"\nTamamlandı. {updated}/{total_nodes} node güncellendi.")
    print("Şimdi POST /reindex çalıştır (Node2Vec artık n2v_embedding kullanacak).")


if __name__ == "__main__":
    main()
