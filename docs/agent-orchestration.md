# Agentic Orchestration — LangGraph Mimarisi

`POST /recommend` arkasındaki LangGraph agent'ı: konuşma hafızalı,
iterasyon-sınırlı, gözlemlenebilir tool-loop.

**Kod:** [`src/agent/graph.py`](../src/agent/graph.py) ·
[`src/agent/tools.py`](../src/agent/tools.py) ·
[`api/routes/recommend.py`](../api/routes/recommend.py)

---

## Graph Yapısı

```mermaid
flowchart TD
    START((başla)) --> A["agent\nLLM: tool çağır mı, bitir mi?\n(iterations += 1)"]
    A -- "tool_calls var\n&& iterations < 8" --> T["tools\ntool'ları çalıştır\ntrace + skorları topla"]
    T --> A
    A -- "tool_calls yok\nVEYA iterasyon sınırı" --> F["final\nJSON: {answer, candidate_ids}"]
    F --> E((END))
```

| Node | Görev |
|---|---|
| `agent` | Konuşma geçmişiyle LLM'i çağırır; tool seçimi LLM'dedir (`tool_choice=auto`) |
| `tools` | Tool'ları çalıştırır. Hata **exception olarak yükselmez** — tool mesajı olarak LLM'e geri gider ("veritabanına erişilemiyor" gibi durumları kullanıcıya dürüstçe iletebilsin). Her çağrının süresi/argümanı `tool_trace`'e, `rank_candidates`/`score_candidate` çıktıları `scored_candidates` havuzuna yazılır |
| `final` | `response_format=json_object` ile **yapılandırılmış** `{answer, candidate_ids}` üretir. Eski "ToolMessage'ları geriye doğru parse etme" yaklaşımının yerini aldı |

## Tool Envanteri

| Tool | Ne zaman |
|---|---|
| `expand_query` | Her sorgunun başında — terim genişletme |
| `cypher_search` | Kesin filtre / kesişim / sayım ("X sertifikalı VE Y'de çalışmış") |
| `vector_search_candidates` | Benzerlik temelli arama |
| `hyde_search` | Sonuç < 5 ise fallback (hipotetik CV embedding'i) |
| `get_candidate_profile` | Tek adayın 2-hop subgraph'ı |
| `score_candidate` / `rank_candidates` | Rubrik kısıtlı toplu LLM puanlaması (bkz. skorlama.md) |

## Hafıza Modeli

> **Durum:** Bu mekanizma backend'de mevcuttur ama **arayüz tarafından
> kullanılmamaktadır.** `session_id` yeniden kullanıldığında `scored_candidates`
> havuzu (add-reducer olduğu için) turlar arasında **birikiyordu**; sonuç olarak
> ikinci ve alakasız bir arama, önceki sorgunun adaylarını geri döndürüyordu.
> Bu yüzden arayüz artık `session_id` göndermiyor ve her arama bağımsızdır.
> API tüketicileri isterse alanı kullanmaya devam edebilir; takip sorusu
> özelliği yeniden açılacaksa önce havuzun tur başına sıfırlanması gerekir.

- `graph.compile(checkpointer=MemorySaver())` — thread bazlı konuşma hafızası.
- `POST /recommend` body'sinde `session_id` alanı: verilirse `thread_id` olarak
  kullanılır ve önceki mesajlar bağlama dahil olur. Verilmezse yeni UUID
  üretilir ve cevapta döner.
- MemorySaver **süreç içi**dir: API yeniden başlarsa hafıza sıfırlanır.
  Kalıcılık gerekirse `SqliteSaver`'a geçilebilir (tek satır değişiklik).

## Sınır ve Hata Politikaları

| Durum | Davranış |
|---|---|
| LLM tool çağırmayı bırakmıyor | `iterations >= 8` → final'e zorlanır (test garantili) |
| Tool exception fırlatıyor (ör. Memgraph kapalı) | Hata tool mesajı olarak LLM'e verilir; sistem promptu "erişilemiyorsa dürüstçe söyle, aday uydurma" der |
| Final LLM çağrısı patlıyor | `{"answer": "Cevap üretilemedi: ...", "candidate_ids": []}` — 500 dönmez |
| `/recommend` içinde beklenmeyen hata | Ham exception istemciye sızmaz; loglanır, jenerik 502 döner |
| "Aday bulunamadı deme" kuralı | Yumuşatıldı: sonuç varsa en yakın 5 listelenir; veri/bağlantı yoksa açıkça söylenir |

## Gözlemlenebilirlik

- Her tool çağrısı loglanır: `[AGENT-TOOL] rank_candidates args=... süre=843ms sonuç=2411 karakter`
- `POST /recommend?debug=true` → cevaba `tool_trace` eklenir:
  ```json
  {"tool": "cypher_search", "args": {"query": "AWS sertifikalı..."}, "ms": 1210, "result_chars": 890}
  ```

## Örnek Trace (temsili)

```
user: "AWS sertifikası olan ve Google'da çalışmış, 5 yıl deneyimli aday"
agent → expand_query                       (312ms)
agent → cypher_search                      (1210ms, 3 aday)
agent → rank_candidates([aday_a, b, c])    (2840ms)
agent → (tool çağrısı yok)
final → {"answer": "3 aday bulundu...", "candidate_ids": ["aday_a", "aday_b", "aday_c"]}
```

## Test

```bash
python -m pytest tests/test_agent.py -v
```

Kapsam (LLM ve tool'lar mock'lu, 8 test): loop'un END'e ulaşması, iterasyon
sınırının zorlanması, tool hatasının exception yerine mesaj olarak iletilmesi,
final ID'lerinin skor havuzuyla eşlenmesi, session hafızasının ikinci soruda
ilk sorunun bağlamını taşıması, yeni session'a bağlam sızmaması.
