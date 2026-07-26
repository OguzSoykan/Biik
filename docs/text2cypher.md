# Text → Cypher → Result → Text Hattı

Doğal dil sorgusunu READ-ONLY Cypher'a çevirip Memgraph'ta çalıştıran ve
sonucu yapılandırılmış cevaba dönüştüren hat. Vector search'e alternatif değil,
**tamamlayıcıdır**: kesin filtre/kesişim/sayım soruları ("X sertifikası olan VE
Y'de çalışmış adaylar") vector search'te zayıf, Cypher'da kesindir.

**Kod:** [`src/cypher_generator.py`](../src/cypher_generator.py)
**Agent tool'u:** `cypher_search` — [`src/agent/tools.py`](../src/agent/tools.py)
**Debug endpoint:** `GET /search/cypher?q=...` — [`api/routes/search.py`](../api/routes/search.py)

---

## Akış

```mermaid
flowchart TD
    A["Doğal dil sorgusu\n(Türkçe)"] --> B["LLM: gpt-4o-mini\nşema + few-shot prompt"]
    B --> C["Ham Cypher"]
    C --> D{"guard_cypher\nREAD-ONLY mi?"}
    D -- "yasaklı keyword /\nMATCH ile başlamıyor" --> B2["Self-correction:\nhata LLM'e geri verilir\n(1 kez)"]
    D -- geçerli --> E["LIMIT yoksa\nLIMIT 50 eklenir"]
    E --> F["Memgraph'ta çalıştır"]
    F -- "syntax hatası" --> B2
    B2 --> C
    F -- başarılı --> G["Row sanitizasyonu\n(embedding alanları temizlenir)"]
    G --> H["aday_id toplama\n(collect_aday_ids)"]
    H --> I["CypherResult\n{query, cypher, rows, aday_ids}"]
    I --> J["Agent / endpoint\ndoğal dil cevap üretir"]
```

İkinci deneme de başarısız olursa hat **boş sonuç + hata mesajı** döner; asla
exception sızdırmaz.

---

## Güvenlik Kuralları (`guard_cypher`)

| Kural | Mekanizma |
|---|---|
| Sadece okuma | `CREATE, MERGE, DELETE, DETACH, SET, REMOVE, DROP, CALL, LOAD, FOREACH, INDEX, CONSTRAINT` keyword'lerinden biri geçiyorsa sorgu **reddedilir** |
| String literal muafiyeti | Keyword taraması string literal'lar çıkarıldıktan sonra yapılır — `name CONTAINS 'delete'` gibi ifadeler yanlış pozitif üretmez |
| Başlangıç zorunluluğu | Sorgu `MATCH` veya `OPTIONAL MATCH` ile başlamalı |
| Sonuç sınırı | `LIMIT` yoksa otomatik `LIMIT 50` eklenir |
| Veri sızıntısı | Row'lardaki `embedding` alanları (iç içe node dict'leri dahil) response'a girmeden temizlenir |
| Markdown temizliği | LLM'in ```` ```cypher ```` bloğu ve sondaki `;` otomatik ayıklanır |

LLM'e verilen şema metni (`GRAPH_SCHEMA_TEXT`) elle yazılmaz —
[`src/labels.py`](../src/labels.py)'daki `REL_ENDPOINTS`, `REQUIRED_PROPS`,
`OPTIONAL_PROPS`, `REL_PROPS` sabitlerinden **otomatik derlenir**. Şemaya yeni
node/ilişki eklendiğinde prompt kendiliğinden güncellenir.

---

## Uçtan Uca Örnekler

Aşağıdaki Cypher çıktıları gpt-4o-mini'nin **gerçek üretimleridir** (guard'dan
geçmiş hali). Row örnekleri temsilidir.

### Örnek 1 — kesişim sorgusu

**Soru:** `AWS sertifikası olan ve Google'da çalışmış adaylar`

```cypher
MATCH (aday:Aday)-[:TAMAMLADI]->(s:Sertifika)
WHERE toLower(s.name) CONTAINS 'aws'
MATCH (aday)-[:CALISTI]->(f:Sirket)
WHERE toLower(f.name) CONTAINS 'google'
RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
LIMIT 50
```

Temsili sonuç:
```json
{"rows": [{"aday_id": "aday_jane_doe", "aday_name": "Jane Doe"}],
 "aday_ids": ["aday_jane_doe"], "attempts": 1, "error": null}
```

### Örnek 2 — sayım + eşik

**Soru:** `Python bilen ve en az 3 projede yer almış adaylar`

```cypher
MATCH (aday:Aday)-[:SAHIP]->(y:Yetenek)
WHERE toLower(y.name) CONTAINS 'python'
MATCH (aday)-[:PROJEDE_YER_ALDI]->(p:Proje)
WITH aday, count(p) AS proje_sayisi
WHERE proje_sayisi >= 3
RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
LIMIT 50
```

### Örnek 3 — bilinen sınır: semantik sorgular

**Soru:** `makine öğrenmesi gerektiren pozisyonlarda çalışmış adaylar`

```cypher
MATCH (aday:Aday)-[:POZISYONUNDA]->(p:Pozisyon)
WHERE p.name CONTAINS 'makine öğrenmesi'
RETURN DISTINCT aday.id AS aday_id, aday.name AS aday_name
LIMIT 50
```

Bu sorgu sözdizimsel olarak geçerlidir ama **muhtemelen 0 sonuç döner**:
pozisyon adları CV'lerde "ML Engineer", "Machine Learning Engineer" gibi geçer,
"makine öğrenmesi" diye değil. Bu, text2cypher'ın yapısal sınırıdır — string
eşleştirme semantik yakınlığı yakalayamaz. Agent sistem promptu bu yüzden şu
yönlendirmeyi içerir: **benzerlik temelli sorular `vector_search_candidates`'a,
kesin filtre/sayım soruları `cypher_search`'e** gider; gerekirse ikisi birlikte
kullanılıp sonuçlar birleştirilir.

---

## Self-Correction

Üretilen Cypher, Memgraph'ta syntax hatası verirse (veya guard reddederse) hata
mesajı LLM'e aynen geri verilir ve **1 kez** yeniden üretim istenir:

```
Bu sorgu şu hatayı verdi:
SyntaxError: line 1 ...

Hatayı düzelterek aynı soruya SADECE geçerli, read-only Cypher sorgusu döndür.
```

İkinci deneme de başarısızsa `CypherResult.error` dolu döner, `rows` boştur.
Her çağrı `logs/process.log`'a loglanır:

```
[TEXT2CYPHER] query='...' cypher='...' rows=12 aday=8 deneme=1
```

---

## Test

```bash
python -m pytest tests/test_cypher_generator.py -v
```

Kapsam: guard'ın 9 yazma-sorgusu tipini reddetmesi, LIMIT ekleme, string
literal muafiyeti, şema metninin 7 label + 12 ilişkiyi içermesi, self-correction
akışı ve embedding temizliği (LLM ve driver mock'lu — 17 test).
