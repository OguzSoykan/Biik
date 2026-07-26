# Veri Şeması ve Programatik Validasyon

CV'lerden çıkarılan knowledge graph'ın şeması ve bu şemayı **kodda zorlayan**
validasyon katmanı. Kurallar artık yalnızca LLM prompt'unda değildir — LLM ne
üretirse üretsin, geçersiz veri Memgraph'a yazılmaz.

**Tek kaynak:** [`src/labels.py`](../src/labels.py) — tüm label/tip/prefix/property
sabitleri. Prompt ([`src/prompts.py`](../src/prompts.py)), Pydantic şeması,
Cypher üretimi ve dokümantasyon hep bu sabitlerden beslenir.

---

## ER Diyagramı

```mermaid
graph LR
    Aday((Aday))
    Yetenek([Yetenek])
    Sirket([Sirket])
    Pozisyon([Pozisyon])
    Egitim([Egitim])
    Sertifika([Sertifika])
    Proje([Proje])

    Aday -- "SAHIP {seviye?, sure_yil?}" --> Yetenek
    Aday -- "CALISTI {rol?, baslangic?, bitis?}" --> Sirket
    Aday -- "POZISYONUNDA {baslangic?, bitis?}" --> Pozisyon
    Aday -- "MEZUN {derece?, mezuniyet_yili?}" --> Egitim
    Aday -- "TAMAMLADI {yil?}" --> Sertifika
    Aday -- "PROJEDE_YER_ALDI {rol?}" --> Proje
    Proje -- KULLANDI --> Yetenek
    Sertifika -- SERTIFIKA_KANITLAR --> Yetenek
    Egitim -- EGITIM_KAZANDIRDI --> Yetenek
    Pozisyon -- POZISYON_GEREKTIRIYOR --> Yetenek
    Proje -- PROJE_SIRKET --> Sirket
    Pozisyon -- POZISYON_SIRKET --> Sirket
```

## Node Tipleri (7)

| Label | ID prefix | Zorunlu | Opsiyonel | Embed edilir mi |
|---|---|---|---|---|
| `Aday` | `aday_` | `name` | — | Hayır |
| `Yetenek` | `skill_` | `name` | — | Evet (`name`) |
| `Sirket` | `sirket_` | `name` | — | Evet (`name`) |
| `Pozisyon` | `pozisyon_` | `name` | — | Evet (`name`) |
| `Egitim` | `egitim_` | `derece` | `kurum`, `yil` | Evet (`derece + kurum`) |
| `Sertifika` | `sertifika_` | `name` | `yil` | Evet (`name`) |
| `Proje` | `proje_` | `name` | `aciklama` | Evet (`name + aciklama`) |

İlişki uç-nokta kuralları kod olarak `REL_ENDPOINTS: dict[type, (source, target)]`
sabitindedir; `SAHIP.seviye ∈ {novice, intermediate, expert}` (`SEVIYE_VALUES`).

**Sistem seviyesi (extraction şeması DIŞI):** `GeriBildirim` node'u ve
`HAKKINDA` ilişkisi (bkz. [feedback-loop.md](feedback-loop.md)) —
`ALL_NODE_LABELS`'a dahil değildir, LLM bunları üretemez.

## ID Formatı

```
{prefix}_{isim}   →  aday_jane_doe, skill_python, sirket_tata_motors
```
Sadece lowercase harf/rakam/underscore; Türkçe karakterler ASCII'ye çevrilir
(ş→s, ı→i, ö→o, ü→u, ç→c, ğ→g). Regex: `^(aday|skill|sirket|pozisyon|egitim|sertifika|proje)_[a-z0-9_]+$`

---

## Validasyon Katmanı

```mermaid
flowchart LR
    LLM["LLM çıkarımı\n(ham JSON)"] --> N["Normalize\n(Entity/Relationship\nmode=before)"]
    N --> P["Pydantic validasyon\n(Literal + regex + property)"]
    P --> G["graph_validator\n(bütünlük)"]
    G -- "errors boş" --> W["Memgraph'a yazılabilir"]
    G -- "errors var" --> R["Hata listesi LLM'e geri\n1 kez yeniden çıkarım"]
    R --> N
```

### 1. Otomatik düzeltme — normalize ([`src/schema.py`](../src/schema.py))

| Sorun | Düzeltme |
|---|---|
| Türkçe karakterli / büyük harfli ID | ASCII + lowercase'e çevrilir |
| `yetenek_` prefix'i | `skill_`'e çevrilir (`PREFIX_ALIASES`) |
| Prefix hiç yok | Label'dan eklenir (`python` → `skill_python`) |
| `name` eksik | ID'den türetilir (`sirket_tata_motors` → "Tata Motors") |
| `seviye: "Expert"` | lowercase'e çevrilir |

### 2. Parse'ta red — Pydantic

- `Entity.label` ve `Relationship.type` **Literal** — 7 label / 12 tip dışındaki
  her değer `ValidationError`. Bu kısıt LLM'in function-calling şemasına da
  **enum** olarak yansır (kaynağında önleme).
- ID regex + label↔prefix uyumu, zorunlu property'ler, `SAHIP.seviye` değerleri.

### 3. Graph bütünlüğü — [`src/graph_validator.py`](../src/graph_validator.py)

`validate_and_normalize(raw) → (GraphData, ValidationReport)`

| Kontrol | Sonuç |
|---|---|
| Duplicate entity (aynı ID) | Birleştirilir — **warning** |
| Dangling edge (uçlardan biri yok) | Atılır — **warning** |
| Ters yönlü ilişki (ör. Yetenek→Aday SAHIP) | Çevrilir — **warning** |
| Uç label'ı uyumsuz ilişki | Atılır — **warning** |
| Duplicate ilişki | Atılır — **warning** |
| Geçersiz entity/ilişki (Literal/property ihlali) | **error** |
| Aday sayısı ≠ 1 | **error** |

`errors` doluysa graph Memgraph'a yazılmaz; `GroqExtractor` hata listesini
LLM'e geri verip **1 kez** yeniden çıkarım dener, yine olmazsa `RuntimeError`.

### Gerçek veri denetimi

```bash
python scripts/validate_outputs.py --verbose
```

Mevcut 147 output dosyasında: **102 temiz, 43 otomatik düzeltilebilir uyarılı,
2 gerçek hatalı** (birinde Aday node'u hiç çıkmamış; birinde `seviye` değerleri
geçersiz — ikisi de yeniden extraction gerektirir).

## Test

```bash
python -m pytest tests/test_schema.py -v   # 20 test
```
