from __future__ import annotations

import os
import time
from typing import Any

from neo4j import GraphDatabase
from openai import OpenAI

from src.labels import EMBEDDABLE_LABELS

_EMBED_MODEL = "text-embedding-3-large"
_DEFAULT_URI = "bolt://localhost:7687"


def embed_query(text: str) -> list[float]:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.embeddings.create(model=_EMBED_MODEL, input=text.strip())
    return response.data[0].embedding


def vector_search(
    query_embedding: list[float],
    label: str,
    top_k: int = 10,
    driver=None,
) -> list[dict[str, Any]]:
    """
    Verilen embedding ile Memgraph vector index'te benzerlik araması yapar.
    Her sonuç: {id, label, score, properties}
    """
    if label not in EMBEDDABLE_LABELS:
        raise ValueError(f"'{label}' için vector index yok. Geçerliler: {EMBEDDABLE_LABELS}")

    idx_name = f"idx_{label.lower()}_embedding"
    query = (
        "CALL vector_search.search($index, $k, $vec) "
        "YIELD node, distance "
        "RETURN node.id AS id, labels(node)[0] AS label, "
        "distance AS score, properties(node) AS props"
    )

    close_after = driver is None
    if driver is None:
        uri = os.getenv("MEMGRAPH_URI", _DEFAULT_URI)
        user = os.getenv("MEMGRAPH_USER", "")
        password = os.getenv("MEMGRAPH_PASSWORD", "")
        auth = (user, password) if user else None
        driver = GraphDatabase.driver(uri, auth=auth)

    try:
        with driver.session() as session:
            result = session.run(
                query,
                index=idx_name,
                k=top_k,
                vec=query_embedding,
            )
            rows = []
            for record in result:
                props = dict(record["props"])
                props.pop("embedding", None)  # embedding'i response'a dahil etme
                rows.append({
                    "id": record["id"],
                    "label": record["label"],
                    "score": record["score"],
                    "properties": props,
                })
            return rows
    finally:
        if close_after:
            driver.close()


def multi_label_vector_search(
    query_embedding: list[float],
    labels: list[str] | None = None,
    top_k_per_label: int = 5,
    driver=None,
) -> list[dict[str, Any]]:
    """
    Birden fazla label'da vector search yapar, sonuçları score'a göre sıralar.
    labels=None → EMBEDDABLE_LABELS içindeki tüm label'lar.
    """
    target_labels = labels or list(EMBEDDABLE_LABELS)

    close_after = driver is None
    if driver is None:
        uri = os.getenv("MEMGRAPH_URI", _DEFAULT_URI)
        user = os.getenv("MEMGRAPH_USER", "")
        password = os.getenv("MEMGRAPH_PASSWORD", "")
        auth = (user, password) if user else None
        driver = GraphDatabase.driver(uri, auth=auth)

    try:
        results: list[dict[str, Any]] = []
        for label in target_labels:
            try:
                hits = vector_search(query_embedding, label, top_k_per_label, driver)
                results.extend(hits)
            except Exception as e:
                print(f"  [WARN] {label} vector search atlandı: {e}")
        results.sort(key=lambda x: x["score"])  # cosine distance → küçük = daha yakın
        return results
    finally:
        if close_after:
            driver.close()
