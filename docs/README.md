# BiIK Teknik Dokümantasyon

CV → Knowledge Graph → GraphRAG aday öneri sisteminin bileşen dokümanları.
Her doküman koddan gerçek örnek ve dosya referansı içerir.

| Doküman | İçerik |
|---|---|
| [veri-semasi.md](veri-semasi.md) | 7 node + 12 ilişki, ID kuralları, Pydantic validasyon katmanı, normalize/otomatik düzeltme, ER diyagramı |
| [text2cypher.md](text2cypher.md) | Text → Cypher → Result → Text hattı: şema-farkında üretim, read-only guard, self-correction, uçtan uca örnekler |
| [skorlama.md](skorlama.md) | Rubrik kısıtlı toplu LLM puanlaması, skill augmentation, eşik ve rozet türetimi, deterministik skordan neden vazgeçildiği |
| [agent-orchestration.md](agent-orchestration.md) | LangGraph mimarisi, tool envanteri, retrieval alaka sıralaması, iterasyon/hata politikaları, tool-trace |

## Hızlı Başlangıç

```bash
# API
uvicorn api.main:app --reload            # http://localhost:8000/docs

# Testler (77 test)
python -m pytest tests/

# Veri sağlığı
python scripts/validate_outputs.py       # şema denetimi (output/*.json)
python scripts/embedding_coverage.py     # Memgraph embedding kapsaması

# Skorlama kalitesi (gold/distractor ayrımı, sözcüksel vs anlamsal)
python -m evaluation.eval_scoring
```

Proje standartları ve klasör yapısı için: [../CLAUDE.md](../CLAUDE.md)
