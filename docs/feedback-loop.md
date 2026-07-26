# Feedback Loop

HR kullanıcısının "bu öneri isabetli miydi?" sinyalini (👍/👎) toplayıp benzer
sorgularda aday sıralamasına geri besleyen uçtan uca döngü.

**Backend:** [`api/routes/feedback.py`](../api/routes/feedback.py) ·
[`src/scoring/feedback.py`](../src/scoring/feedback.py)
**Frontend (Biik-FE):** `components/FeedbackButtons.jsx` · `pages/Feedback.jsx`

---

## Akış

```mermaid
flowchart LR
    U["HR kullanıcısı\naday kartında 👍/👎"] --> P["POST /feedback"]
    P --> E["Sorgu embed edilir\n(text-embedding-3-large)"]
    E --> M["(:GeriBildirim)-[:HAKKINDA]->(:Aday)\nMemgraph'a yazılır"]
    M --> R["Sonraki aramalarda\nrank_candidates"]
    R --> S["Benzer sorgu mu?\ncosine > 0.85"]
    S -- evet --> A["net feedback → skor ±5\n(breakdown.feedback_adjustment)"]
    S -- hayır --> N["etkisiz"]
```

## Veri Modeli

`GeriBildirim` node'u **sistem seviyesidir** — CV extraction şemasına
(`ALL_NODE_LABELS`) dahil değildir; LLM üretemez, `validate_and_normalize`
kabul etmez. Yalnızca `/feedback` endpoint'i yazar.

```
(:GeriBildirim {
    id: "feedback_<uuid12>",
    query: "<arama sorgusu>",
    verdict: "up" | "down",
    comment: <opsiyonel>,
    session_id: <opsiyonel>,
    query_embedding: [3072 float],   // benzerlik karşılaştırması için
    timestamp: "<ISO-8601 UTC>"
})-[:HAKKINDA]->(:Aday)
```

## API Sözleşmesi

### `POST /feedback`

```json
{"query": "5 yıl Python deneyimli backend dev", "aday_id": "aday_jane_doe",
 "verdict": "up", "session_id": "<ops.>", "comment": "<ops., max 2000>"}
```

- `aday_id` regex ile doğrulanır (`^aday_[a-z0-9_]+$`), aday Memgraph'ta yoksa **404**
- `verdict` yalnızca `"up" | "down"` (Pydantic Literal)
- Sorgu embed'i başarısız olursa feedback yine kaydedilir (`query_embedding: null`,
  benzerlik beslemesinden düşer)
- Dönüş: `{"id": "feedback_...", "aday_id": "...", "verdict": "...", "status": "recorded"}`

### `GET /feedback/stats`

```json
{"total_candidates_with_feedback": 2,
 "stats": [{"aday_id": "aday_jane_doe", "aday_name": "Jane Doe",
            "up": 4, "down": 1, "net": 3}]}
```

## Re-ranking Mekanizması

[`src/scoring/feedback.py`](../src/scoring/feedback.py) — saf, test edilebilir fonksiyonlar:

1. `rank_candidates` skorlamayı bitirdikten sonra adayların feedback'lerini çeker.
2. Mevcut sorgunun embedding'i, her feedback'in `query_embedding`'iyle
   karşılaştırılır; **cosine > 0.85** (`SIMILARITY_THRESHOLD`) olanlar "benzer
   sorgu" sayılır. Alakasız sorgulardaki oylar adayın puanını etkilemez.
3. Benzer sorgu feedback'lerinin neti (up − down) hesaplanır ve
   **±5 puanla sınırlanır** (`MAX_ADJUSTMENT`).
4. Skor `[0, 100]` içinde kalarak güncellenir; düzeltme
   `breakdown.feedback_adjustment` alanında **görünür** (nedensellik korunur).
5. DB/embedding hatasında besleme sessizce atlanır — arama asla feedback
   yüzünden kırılmaz.

Eşik ve sınır `src/scoring/feedback.py` başındaki sabitlerden ayarlanır.
Tasarım gerekçesi: ±5 sınırı feedback'in deterministik skoru **ezmesini değil,
eşit adaylar arasında ayrım yapmasını** amaçlar; benzerlik eşiği bir sorgudaki
oyların alakasız aramalara sızmasını önler.

## Frontend Akışı

- Arama sonuç kartlarının altında 👍/👎 (`FeedbackButtons`): oy verilince
  `POST /feedback` çağrılır, seçim görsel olarak sabitlenir, tekrar oy engellenir.
- "Geri Bildirim" sayfası: `GET /feedback/stats`'tan aday bazlı 👍/👎/net tablosu.
- `Search` sayfası `/recommend` cevabındaki `session_id`'yi saklayıp sonraki
  sorgu ve feedback'lere ekler (konuşma hafızası + feedback ilişkilendirmesi).

## Gizlilik

- `comment` kişisel veri içerebilir: **log'a yazılmaz**, yalnızca Memgraph'ta
  saklanır. Log satırı yalnızca `aday_id` ve `verdict` içerir.

## Test

```bash
python -m pytest tests/test_feedback.py -v   # 13 test
```

Kapsam: request validasyonu (yanlış prefix / geçersiz verdict / boş query),
cosine kenar durumları, düzeltme yönü ve ±5 sınırı, benzerlik eşiği altındaki
feedback'in yok sayılması, skor clamp'i.
