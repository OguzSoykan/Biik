# BiIK — Proje Standartları ve Geliştirme Rehberi

## Proje Özeti

BiIK, Türkçe HR ekipleri için CV'lerden knowledge graph üreten ve GraphRAG tabanlı aday öneri sistemi kuran bir Python pipeline'ıdır.

**Teknoloji yığını:** Python 3.10+ · Pydantic v2 · OpenAI API · Memgraph · LangGraph
**Geliştirme ortamı:** VS Code + Claude Code

---

## Klasör Yapısı

```
BiIK/
├── data/                     # Ham CV JSON'ları
├── output/                   # İşlenmiş graph JSON'lar + .written sentinel'ları
├── uploads/                  # Yüklenen ham dosyalar
├── src/
│   ├── base.py               # Abstract sınıflar (BaseExtractor, BaseEmbedder, BaseWriter)
│   ├── schema.py             # Pydantic modelleri — label/tip/ID/property validasyonu + normalize
│   ├── graph_validator.py    # Graph bütünlüğü: dangling edge, ilişki yönü, Aday sayısı
│   ├── labels.py             # Label/tip sabitleri + REL_ENDPOINTS + REQUIRED_PROPS — TEK KAYNAK
│   ├── embed_text.py         # Label bazlı embedding metni üretimi (embed_text_for)
│   ├── cypher_generator.py   # Text→Cypher hattı: şema-farkında LLM + read-only guard
│   ├── prompts.py            # Türkçe sistem promptu
│   ├── groq_extractor.py     # LLM extraction — OpenAI gpt-4o-mini (sınıf adı tarihsel)
│   ├── openai_embedder.py    # Embedding — OpenAI text-embedding-3-large
│   ├── memgraph_writer.py    # Graph DB yazıcı — batch Cypher + index yönetimi
│   ├── node2vec_config.py    # Node2Vec parametreleri — Node2VecConfig dataclass
│   ├── node2vec_runner.py    # Node2Vec çalıştırıcı — Node2VecRunner sınıfı
│   ├── vector_search.py      # Memgraph vector index araması (tek/çok label)
│   ├── graph_retriever.py    # Aday merkezli 2-hop subgraph çekici
│   ├── query_expander.py     # Query expansion + HyDE + decompose
│   ├── candidate_scorer.py   # LLM tabanlı aday puanlama
│   └── agent/
│       ├── graph.py          # LangGraph agent (agent → tools döngüsü)
│       └── tools.py          # Agent tool'ları (expand, vector_search, score, hyde...)
├── api/
│   ├── main.py               # FastAPI app, CORS, router kayıtları
│   └── routes/
│       ├── ingest.py         # POST /ingest, POST /ingest/batch
│       ├── convert.py        # POST /convert
│       ├── extract.py        # POST /extract (singleton GroqExtractor)
│       ├── embed.py          # POST /embed (singleton OpenAIEmbedder)
│       ├── write.py          # POST /write (singleton MemgraphWriter + sentinel)
│       ├── candidates.py     # GET /candidates
│       ├── reindex.py        # POST /reindex — Node2Vec tetikleyici
│       ├── search.py         # GET /search — vector search
│       ├── recommend.py      # POST /recommend — LangGraph agent
│       └── process.py        # POST /bulk-process → job_id; arka plan pipeline + GET /process/events/{id} (yeniden bağlanabilir SSE)
├── requirements.txt
├── .env                      # API key'ler (git'e gitmesin)
├── .gitignore
└── CLAUDE.md                 # Bu dosya
```

---

## Şema Standartları

### Node Tipleri (label field — tam olarak bu 7 değerden biri)

| Label | Türkçe | Zorunlu Properties |
|-------|--------|-------------------|
| `Aday` | Aday | `name` |
| `Yetenek` | Skill | `name` |
| `Sirket` | Şirket | `name` |
| `Pozisyon` | Pozisyon | `name` |
| `Egitim` | Eğitim | `derece`, `kurum?`, `yil?` |
| `Sertifika` | Sertifika | `name`, `yil?` |
| `Proje` | Proje | `name`, `aciklama?` |

### Relation Tipleri ve Yönleri (12 tip)

**Aday merkezli (7 tip)**

| Tip | Source | Target | Properties |
|-----|--------|--------|------------|
| `SAHIP` | Aday | Yetenek | `seviye?` (novice/intermediate/expert), `sure_yil?` |
| `CALISTI` | Aday | Sirket | `rol?`, `baslangic?`, `bitis?` |
| `POZISYONUNDA` | Aday | Pozisyon | `baslangic?`, `bitis?` |
| `MEZUN` | Aday | Egitim | `derece?`, `mezuniyet_yili?` |
| `TAMAMLADI` | Aday | Sertifika | `yil?` |
| `PROJEDE_YER_ALDI` | Aday | Proje | `rol?` |
| `KULLANDI` | Proje | Yetenek | — |

**Bağlam ilişkileri (5 tip) — CV'de açıkça ima ediliyorsa**

| Tip | Source | Target | Açıklama |
|-----|--------|--------|----------|
| `SERTIFIKA_KANITLAR` | Sertifika | Yetenek | Sertifika hangi skill'i kanıtlıyor |
| `EGITIM_KAZANDIRDI` | Egitim | Yetenek | Eğitim hangi teknik skill'leri kapsadı |
| `POZISYON_GEREKTIRIYOR` | Pozisyon | Yetenek | Pozisyon hangi skill'leri gerektirdi |
| `PROJE_SIRKET` | Proje | Sirket | Proje hangi şirkette yapıldı |
| `POZISYON_SIRKET` | Pozisyon | Sirket | Pozisyon hangi şirkette tutuldu |

**Sistem seviyesi (extraction şeması DIŞI — LLM üretemez)**

| Tip | Source | Target | Açıklama |
|-----|--------|--------|----------|
| `HAKKINDA` | GeriBildirim | Aday | HR kullanıcısının 👍/👎 geri bildirimi (POST /feedback yazar) |

### ID Formatı

```
{node_tipi_prefix}_{isim_lowercase_underscore}

Örnekler:
  aday_jaroslav_chechnik
  skill_python
  sirket_tata_motors
  egitim_vit_ap_university
  proje_smart_parking_system
```

**Kurallar:**
- Sadece lowercase harf, rakam, underscore
- Türkçe karakter yok (ş→s, ı→i, ö→o, ü→u, ç→c, ğ→g)
- Prefix zorunlu: `aday_`, `skill_`, `sirket_`, `pozisyon_`, `egitim_`, `sertifika_`, `proje_`

### Programatik Validasyon (Aşama 1 güçlendirmesi)

Şema kuralları artık sadece prompt'ta değil, kodda da zorlanır:
- `src/schema.py`: `Entity.label` ve `Relationship.type` Literal — geçersiz değer parse'ta reddedilir.
  ID normalize edilir (Türkçe karakter → ASCII, `yetenek_` → `skill_`), eksik `name` ID'den türetilir,
  zorunlu property'ler (`REQUIRED_PROPS`) ve `SAHIP.seviye` değerleri doğrulanır.
- `src/graph_validator.py` → `validate_and_normalize(raw)`: dangling edge atılır, ters yönlü
  ilişki çevrilir, uç label'ı uyumsuz ilişki atılır, duplicate entity birleştirilir (warning);
  geçersiz entity/tip ve Aday sayısı ≠ 1 error'dur — error'lu graph Memgraph'a yazılmaz.
- `GroqExtractor.extract()`: validasyon hatalarını LLM'e geri verip 1 kez düzeltme denemesi yapar.
- Mevcut output dosyalarını denetlemek için: `python scripts/validate_outputs.py [--verbose]`
- Testler: `python -m pytest tests/`

---

## Kod Standartları

### Genel Kurallar

- **Pydantic v2** kullan: `model_dump()`, `model_validate_json()`, `model_json_schema()`
- `model.schema()` veya `model.dict()` kullanma — Pydantic v1 API'si
- Her yeni implementasyon `src/base.py`'daki abstract sınıftan türemeli
- **String literal label/type kullanma** — her zaman `src/labels.py`'dan import et:
  ```python
  from src.labels import NODE_YETENEK, REL_CALISTI  # doğru
  entity.label == "Yetenek"                          # yanlış
  ```

### Singleton Pattern (API route'ları)

Her route modülünde extractor/embedder/writer modül seviyesinde tek instance olarak tutulur:
```python
_extractor: GroqExtractor | None = None

def get_extractor() -> GroqExtractor:
    global _extractor
    if _extractor is None:
        _extractor = GroqExtractor()
    return _extractor
```
Bu pattern `extract.py`, `embed.py`, `write.py` içinde uygulanmıştır.

### Hata Yönetimi

- Her LLM çağrısında max 4 retry
- 429 hatası alınca hata mesajındaki `"try again in Xs"` değeri parse edilir, üstüne 5s eklenerek beklenir
- Default fallback: 60 saniye
- Hata olan adımı atla, diğerlerine devam et

### Environment Variables

```bash
OPENAI_API_KEY=...                    # Extraction (gpt-4o-mini) + Embedding (text-embedding-3-large)
MEMGRAPH_URI=...                      # Opsiyonel, default: bolt://localhost:7687
MEMGRAPH_USER=...                     # Opsiyonel
MEMGRAPH_PASSWORD=...                 # Opsiyonel
MEMGRAPH_VECTOR_INDEX_CAPACITY=...    # Opsiyonel, default: 10000 (mevcut index'i değiştirmek DROP+CREATE ister)
```

`.env` dosyası git'e gitmez. Yeni değişken eklenince hem `.env`'e hem bu dokümana yaz.

### Import Sırası

```python
# 1. Standart kütüphane
import os, time, json

# 2. Üçüncü parti
from openai import OpenAI

# 3. Proje içi
from src.labels import NODE_YETENEK, REL_CALISTI
from src.schema import GraphData
from src.base import BaseExtractor
```

---

## Aşama Durumu

| Aşama | Ne | Durum |
|-------|----|-------|
| 1 | Kural tabanlı extraction | ✅ Tamamlandı (arşivde) |
| 2 | LLM extraction (OpenAI gpt-4o-mini) | ✅ Tamamlandı |
| 3 | Embedding (OpenAI text-embedding-3-large) | ✅ Tamamlandı |
| 4 | Memgraph'a yazma + Node2Vec | ✅ Tamamlandı |
| 5 | RAG Pipeline (vector search + GraphRetriever + hibrit skorlama) — bkz. docs/skorlama.md | ✅ Tamamlandı |
| 5b | Text→Cypher hattı (`cypher_search` + GET /search/cypher) — bkz. docs/text2cypher.md | ✅ Tamamlandı |
| 6 | LangGraph Agent (/recommend): konuşma hafızası (session_id), iterasyon sınırı, tool-trace — bkz. docs/agent-orchestration.md | ✅ Tamamlandı |
| 7 | Feedback loop (POST /feedback + re-ranking ±5) — bkz. docs/feedback-loop.md | ✅ Tamamlandı |

Bileşen dokümanları: `docs/README.md`

---

## Aşama 3 — Embedding Detayı

**Model:** `text-embedding-3-large` (OpenAI)
**Boyut:** 3072-dim
**Kütüphane:** `openai`

**Ne embed edilir** (`src/labels.py` → `EMBEDDABLE_LABELS`, metin üretimi `src/embed_text.py`):
- `Yetenek`: `name` field'ı
- `Pozisyon`: `name` field'ı
- `Proje`: `name + aciklama` birleşimi
- `Sirket`: `name` field'ı
- `Egitim`: `derece + kurum` birleşimi (Egitim'de `name` yoktur!)
- `Sertifika`: `name` field'ı
- `Aday` embed edilmez
- `name` eksikse ID'den türetilir (`skill_machine_learning` → "Machine Learning")

**Batch:** Embedding'ler 100'lük batch'lerle tek API çağrısında gönderilir.
**Eksik embedding telafisi:** `POST /reindex-embeddings` — Memgraph'ta `embedding IS NULL`
olan embed edilebilir node'ları bulur ve tamamlar. Kapsama raporu:
`python scripts/embedding_coverage.py`

**Çıktı:** Her entity'nin `properties` dict'ine `embedding: List[float]` eklenir
**Rate limit:** Dakikada 1500 token — `time.sleep(0.1)` yeterli

---

## Aşama 4 — Memgraph + Node2Vec Detayı

**Bağlantı:** Bolt protokolü, `neo4j` Python driver, port 7687
**Query dili:** Cypher
**Singleton:** `api/routes/write.py` → `get_writer()` — driver bağlantısı yeniden kullanılır

### Index Yönetimi

`MemgraphWriter.__init__` içinde otomatik çalışır:
- **ID index:** Tüm node label'ları için `CREATE INDEX ON :Label(id)` — sorgu hızı
- **Vector index:** `EMBEDDABLE_LABELS` için `vector_search.create_index(...)` — Aşama 5 araması

### Sentinel Mekanizması

`POST /write` başarıyla tamamlanınca `output/{stem}_graph.written` dosyası oluşturulur.
Aynı dosya tekrar gönderilirse Memgraph'a yazmadan `{cached: true}` döner.
`GET /candidates` bu dosyayı kontrol ederek `"written"` status'unu belirler.

### Node2Vec

**Config:** `src/node2vec_config.py` → `Node2VecConfig` dataclass
**Runner:** `src/node2vec_runner.py` → `Node2VecRunner` sınıfı
**Endpoint:** `POST /reindex` — query param'larla config override edilebilir

```
POST /reindex                           → default config (p=2.0, q=0.5, size=64)
POST /reindex?p=1.0&q=1.0              → random walk (BFS/DFS dengesi)
POST /reindex?vector_size=128           → daha büyük vektör
```

Tune etmek için `src/node2vec_config.py` içindeki `DEFAULT_CONFIG`'i değiştir
veya `/reindex` endpoint'ini farklı query param'larla çağır.

> **Aşama 5 başlamadan önce `POST /reindex` çalıştırılmalıdır.**

---

## Batch Transaction

`MemgraphWriter` node ve relation'ları label/type bazında gruplandırarak `UNWIND` ile yazar:
```cypher
UNWIND $nodes AS node
MERGE (n:Yetenek {id: node.id})
SET n += node.props
```
Her CV için iki transaction: biri tüm node'lar, biri tüm relation'lar.

---

## Git Kuralları

```
.gitignore içermeli:
  .env
  data/
  output/
  uploads/
  logs/
  __pycache__/
  *.pyc
  .venv/
  *.code-workspace
```

Commit mesajı formatı:
```
[Aşama N] Ne yapıldı

Örnekler:
  [Aşama 4] Node2Vec runner ve reindex endpoint eklendi
  [Aşama 4] labels.py ile string literal tutarsızlıkları giderildi
```
