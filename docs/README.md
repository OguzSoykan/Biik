# BiIK Teknik Dokümantasyon

CV → Knowledge Graph → GraphRAG aday öneri sisteminin bileşen dokümanları.
Her doküman koddan gerçek örnek ve dosya referansı içerir.

| Doküman | İçerik |
|---|---|
| [veri-semasi.md](veri-semasi.md) | 7 node + 12 ilişki, ID kuralları, Pydantic validasyon katmanı, normalize/otomatik düzeltme, ER diyagramı |
| [text2cypher.md](text2cypher.md) | Text → Cypher → Result → Text hattı: şema-farkında üretim, read-only guard, self-correction, uçtan uca örnekler |
| [skorlama.md](skorlama.md) | Deterministik skor formülü ve ağırlıkları, graph kanıtlı nedensellik (evidence), LLM'in anlatıyla sınırlı rolü |
| [agent-orchestration.md](agent-orchestration.md) | LangGraph mimarisi, tool envanteri, konuşma hafızası (session), iterasyon/hata politikaları, tool-trace |
| [feedback-loop.md](feedback-loop.md) | GeriBildirim veri modeli, /feedback API'si, ±5 puanlık re-ranking beslemesi, FE akışı, gizlilik |
| [../pahses.md](../pahses.md) | Dış değerlendirme bulguları ve faz faz iyileştirme planı (uygulandı) |

## Hızlı Başlangıç

```bash
# API
uvicorn api.main:app --reload            # http://localhost:8000/docs

# Testler (84 test)
python -m pytest tests/

# Veri sağlığı
python scripts/validate_outputs.py       # şema denetimi (output/*.json)
python scripts/embedding_coverage.py     # Memgraph embedding kapsaması
```

Proje standartları ve klasör yapısı için: [../CLAUDE.md](../CLAUDE.md)
