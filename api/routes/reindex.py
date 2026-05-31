from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from src.node2vec_config import DEFAULT_CONFIG, Node2VecConfig
from src.node2vec_runner import Node2VecRunner

router = APIRouter()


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
