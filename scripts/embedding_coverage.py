"""
Memgraph'taki embedding kapsamasını raporlar:
label başına toplam node / embedding'li node / eksik node sayısı.

Kullanım:
    python scripts/embedding_coverage.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from neo4j import GraphDatabase

from src.labels import ALL_NODE_LABELS, EMBEDDABLE_LABELS  # noqa: E402

load_dotenv()

_DEFAULT_URI = "bolt://localhost:7687"


def main() -> int:
    uri = os.getenv("MEMGRAPH_URI", _DEFAULT_URI)
    user = os.getenv("MEMGRAPH_USER", "")
    password = os.getenv("MEMGRAPH_PASSWORD", "")
    auth = (user, password) if user else None

    driver = GraphDatabase.driver(uri, auth=auth)
    try:
        with driver.session() as session:
            print(f"Memgraph: {uri}\n")
            print(f"{'Label':<12} {'Toplam':>8} {'Embedding':>10} {'Eksik':>8} {'Kapsama':>9}")
            print("-" * 52)
            total_missing = 0
            for label in sorted(ALL_NODE_LABELS):
                row = session.run(
                    f"MATCH (n:{label}) "
                    "RETURN count(n) AS total, "
                    "count(CASE WHEN n.embedding IS NOT NULL THEN 1 END) AS embedded"
                ).single()
                total, embedded = row["total"], row["embedded"]
                missing = total - embedded
                embeddable = label in EMBEDDABLE_LABELS
                if embeddable:
                    total_missing += missing
                coverage = f"{100 * embedded / total:.1f}%" if total else "—"
                note = "" if embeddable else "  (embed edilmez)"
                print(f"{label:<12} {total:>8} {embedded:>10} {missing:>8} {coverage:>9}{note}")

            print("-" * 52)
            if total_missing:
                print(f"\nEksik embedding'li {total_missing} node var.")
                print("Düzeltmek için: POST /reindex-embeddings")
            else:
                print("\nTüm embed edilebilir node'lar embedding'li. ✓")
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
