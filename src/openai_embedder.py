from __future__ import annotations

import os
import time

from openai import OpenAI

from src.base import BaseEmbedder
from src.embed_text import embed_text_for
from src.labels import EMBEDDABLE_LABELS
from src.schema import GraphData

_MODEL = "text-embedding-3-large"
_BATCH_SIZE = 100
_INTER_BATCH_DELAY = 0.1


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        print(f"[SİSTEM] OpenAI Embedding Modu Aktif ({_MODEL})...")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Metin listesini batch'ler halinde embed eder, sıra korunur."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start:start + _BATCH_SIZE]
            response = self.client.embeddings.create(model=_MODEL, input=batch)
            # API sırayı korur ama index üzerinden garanti altına al
            ordered = sorted(response.data, key=lambda d: d.index)
            vectors.extend(d.embedding for d in ordered)
            if start + _BATCH_SIZE < len(texts):
                time.sleep(_INTER_BATCH_DELAY)
        return vectors

    def embed(self, graph_data: GraphData) -> GraphData:
        targets = []
        texts = []
        skipped_label = 0
        skipped_empty = 0
        skipped_cached = 0

        for entity in graph_data.entities:
            if entity.label not in EMBEDDABLE_LABELS:
                skipped_label += 1
                continue

            if len(entity.properties.get("embedding") or []) > 0:
                skipped_cached += 1
                continue

            text = embed_text_for(entity.label, entity.properties, entity.id)
            if not text:
                print(f"  [WARN] '{entity.id}' için embed metni türetilemedi, atlanıyor.")
                skipped_empty += 1
                continue

            targets.append(entity)
            texts.append(text)

        if texts:
            vectors = self.embed_texts(texts)
            for entity, vector in zip(targets, vectors):
                entity.properties["embedding"] = vector

        print(
            f"  [EMBED] {len(texts)} embed edildi | "
            f"{skipped_cached} zaten embedding'li | "
            f"{skipped_label} label dışı atlandı | "
            f"{skipped_empty} boş metin atlandı"
        )
        return graph_data
