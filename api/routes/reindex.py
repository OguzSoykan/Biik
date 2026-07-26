from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Query

from src.embed_text import embed_text_for
from src.labels import EMBEDDABLE_LABELS
from src.node2vec_config import DEFAULT_CONFIG, Node2VecConfig
from src.node2vec_runner import Node2VecRunner

router = APIRouter()


@router.post("/reindex-embeddings")
async def reindex_embeddings():
    """
    Memgraph'ta embedding'i eksik (NULL) olan embed edilebilir node'ları bulur,
    label bazlı metin üretip embed eder ve geri yazar.

    Eski pipeline'ın atladığı node'ları (ör. name'siz Egitim node'ları,
    Sertifika node'ları) telafi etmek için kullanılır.
    """
    from api.routes.embed import get_embedder
    from api.routes.write import get_writer

    def _run() -> dict:
        writer = get_writer()
        driver = writer._driver
        embedder = get_embedder()

        fixed_by_label: dict[str, int] = {}
        skipped_no_text = 0

        with driver.session() as session:
            for label in sorted(EMBEDDABLE_LABELS):
                rows = session.run(
                    f"MATCH (n:{label}) WHERE n.embedding IS NULL "
                    "RETURN n.id AS id, properties(n) AS props"
                )
                missing = [(r["id"], dict(r["props"])) for r in rows]
                if not missing:
                    continue

                ids, texts = [], []
                for node_id, props in missing:
                    text = embed_text_for(label, props, node_id or "")
                    if not text:
                        skipped_no_text += 1
                        continue
                    ids.append(node_id)
                    texts.append(text)

                if not texts:
                    continue

                vectors = embedder.embed_texts(texts)
                session.run(
                    "UNWIND $pairs AS pair "
                    f"MATCH (n:{label} {{id: pair.id}}) "
                    "SET n.embedding = pair.vec",
                    pairs=[{"id": i, "vec": v} for i, v in zip(ids, vectors)],
                )
                fixed_by_label[label] = len(ids)

        return {
            "status": "ok",
            "fixed_total": sum(fixed_by_label.values()),
            "fixed_by_label": fixed_by_label,
            "skipped_no_text": skipped_no_text,
        }

    try:
        return await asyncio.to_thread(_run)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding reindex başarısız: {e}")


@router.post("/reindex")
async def reindex(
    p: float = Query(DEFAULT_CONFIG.p, description="Geri dönme olasılığı"),
    q: float = Query(DEFAULT_CONFIG.q, description="Uzağa gitme olasılığı"),
    num_walks: int = Query(DEFAULT_CONFIG.num_walks, description="Her node'dan kaç yol"),
    walk_length: int = Query(DEFAULT_CONFIG.walk_length, description="Her yol kaç adım"),
    vector_size: int = Query(DEFAULT_CONFIG.vector_size, description="Vektör boyutu"),
):
    """
    Node2Vec'i tüm graph üzerinde çalıştırır.
    Query param'larla config override edilebilir.

    Örnekler:
      POST /reindex                          → default config
      POST /reindex?p=1.0&q=1.0             → random walk (BFS/DFS dengesi)
      POST /reindex?vector_size=128          → daha büyük vektör
    """
    config = Node2VecConfig(
        p=p,
        q=q,
        num_walks=num_walks,
        walk_length=walk_length,
        vector_size=vector_size,
    )

    try:
        from api.routes.write import get_writer
        writer = get_writer()
        driver = writer._driver

        # 1. Text embedding'leri geçici property'ye yedekle
        with driver.session() as session:
            session.run(
                "MATCH (n) WHERE n.embedding IS NOT NULL "
                "AND size(n.embedding) = 3072 "
                "SET n._text_emb = n.embedding"
            )

        # 2. Node2Vec çalıştır — `embedding` property'sine yazar (64-dim)
        runner = Node2VecRunner(session_factory=driver.session, config=config)
        result = runner.run()

        # 3. node2vec çıktısını n2v_embedding'e taşı, text embedding'leri geri yükle
        with driver.session() as session:
            session.run(
                "MATCH (n) WHERE n.embedding IS NOT NULL "
                "SET n.n2v_embedding = n.embedding "
                "REMOVE n.embedding"
            )
            session.run(
                "MATCH (n) WHERE n._text_emb IS NOT NULL "
                "SET n.embedding = n._text_emb "
                "REMOVE n._text_emb"
            )

        verification = runner.verify()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"status": "ok", "result": result, "verification": verification}
