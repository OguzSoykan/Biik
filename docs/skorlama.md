# Aday Skorlama: Rubrik Kısıtlı, Toplu Karşılaştırmalı LLM Puanlaması

Puanı LLM verir, ama serbest değil: neyin puanlanacağını ve puan bantlarının ne
anlama geldiğini bir **rubrik** belirler ve tüm adaylar **tek çağrıda birlikte**
değerlendirilir, böylece puanlar birbirine göre anlam kazanır.

**Kod:** [`src/candidate_scorer.py`](../src/candidate_scorer.py) ·
[`src/graph_retriever.py`](../src/graph_retriever.py) (profil bağlamı) ·
[`src/agent/graph.py`](../src/agent/graph.py) (eşik filtresi)

---

## Akış

```mermaid
flowchart LR
    Q["Sorgu"] --> R["retrieval\n(en alakalı ~20 aday)"]
    R --> G["GraphRetriever\nher aday için 2-hop profil"]
    G --> B["score_many\nTEK toplu LLM çağrısı\n(rubrik + karşılaştırma)"]
    B --> F["eşik filtresi\nscore >= 30"]
    F --> O["API cevabı\n(final seçimi başta, gerisi skora göre)"]
    B -- "toplu çağrı hata verirse" --> S["aday başına tek tek puanlama"]
    S --> F
```

---

## Rubrik

`_RUBRIC` altı kuraldan oluşur; özü şudur:

| Kural | Neden |
|---|---|
| Yalnızca sorguda **açıkça istenen** kriterler puanlanır | Sorguda geçmeyen bir eksiklik (ör. deneyim) adayı cezalandırmamalı |
| İstenen tüm kriterler karşılanıyorsa **90-100**; tek kriterli sorgu tam karşılanıyorsa **100** | "MEF mezunu" arandığında MEF mezunu adayın puanı tam olmalı; eskiden bu aday 0 alıp "uygun değil" damgası yiyordu |
| Kısmen karşılanıyorsa orantılı **40-85**, ana kriter yoksa **40 altı** | Bantların anlamı sabitlenir, model rastgele orta puan vermez |
| İstenmeyen şey için **ceza yok** | Sorgunun kapsamı dışına çıkılmaz |
| Profilde olmayan bilgi **uydurulmaz** | Halüsinasyon yerine "karşılanmadı" |
| Tüm 0-100 aralığı kullanılır | Herkesin 55 aldığı sıkışma önlenir |

Eşit derecede uyan adaylara **aynı puanı vermek serbesttir**: yapay fark
üretilmez, eşitler arasındaki seçim kullanıcıya bırakılır.

---

## Toplu karşılaştırmalı çağrı

`score_many` tüm adayları tek prompt'a koyar (`_BATCH_PROMPT`). Üç faydası var:

1. **Karşılaştırma:** model adayları yan yana görür, puanlar birbirine göre tutarlı olur. Aday başına ayrı çağrıda model diğerlerini görmediği için herkese 90 verebiliyordu.
2. **Hız ve maliyet:** 20 çağrı yerine 1 çağrı — puanlama ~70 saniyeden ~25 saniyeye indi.
3. **Tek standart:** aynı çağrı içinde tek bir değerlendirme ölçütü uygulanır.

**Position bias önlemi:** adaylar prompt'a sorguya göre tohumlanmış rastgele
sırayla konur ve "önce hepsini oku, sıradaki yeri puanı etkilemesin" denir.

**Güvenlik ağı:** toplu yanıt bozulur veya bir adayı atlarsa, o aday
`score()` ile tek tek puanlanır; hat çökmez.

---

## Profil bağlamı ve skill augmentation

`GraphRetriever.get_candidate_context` adayın 2-hop komşuluğunu çeker. Kritik
nokta: bir adayın **efektif** beceri kümesi yalnızca `SAHIP` kenarları değildir.
Bazı CV'lerde çıkarım beceriyi adaya değil sadece projeye bağlar; bu adaylar
"beceriksiz" görünüp aramadan düşüyordu. Bu yüzden `_augment_skills`,
`KULLANDI` (proje), `EGITIM_KAZANDIRDI` ve `SERTIFIKA_KANITLAR` yollarıyla
kanıtlanan becerileri de profile ekler ve `source` alanıyla etiketler
(`[proje]`, `[egitim]`, `[sertifika]`), böylece LLM kanıtın dolaylı olduğunu görür.

**Deneyim hesabı koddan gelir, LLM'den değil:** `_total_experience_years`
`CALISTI` tarihlerinden toplam deneyimi hesaplar ve **örtüşen dönemleri
birleştirir**. Birleştirme olmadan, aynı yıllarda birden çok pozisyonu olan bir
hekim "147 yıl deneyim" olarak görünüyordu; birleştirmeyle aynı profil 32 yıl
veriyor. LLM tarih aritmetiğinde zayıf olduğu için bu sayı ona hazır verilir.

---

## Eşik ve rozet

- **Rozet** (`oneri`) puandan **türetilir** (`_oneri_from_score`): ≥65 "evet", ≥40 "belki", altı "hayır". Böylece rozet ile sayı çelişemez; eskiden 85 puanlı aday "belki" görünebiliyordu.
- **Eşik:** `run_agent` içinde `_MIN_SCORE = 30` altındaki adaylar cevaptan **düşer**. Eskiden ajan listeyi beşe tamamlamak için alakasız adayı 0 puanla da olsa listeliyordu; artık uygun aday azsa az gösterilir.

---

## Neden deterministik skordan vazgeçildi

Önceki sürümde skor deterministik bir çekirdekten (ağırlıklı `skill_match`,
`position_match`, `evidence_bonus`, `experience_match`) geliyordu ve LLM yalnızca
anlatı üretiyordu. Tekrarlanabilir olması avantajdı, ancak
[`evaluation/eval_scoring.py`](../evaluation/eval_scoring.py) ile ölçünce iki
yapısal kusur çıktı:

1. `skill_match`, sorgu genişletmesinden gelen **on terimin tamamı** üzerinden ortalama alıyordu; bu on terimden ikisine sahip gerçek bir eşleşme 0.05 alıyor, toplam puan 100 üzerinden 3 çıkıyordu. Yani her aday "uygunsuz" görünüyordu. Toplama düzeltilince (yalnızca eşleşen becerilerin ortalaması + hafif kapsam bonusu) gold adayların ortalama puanı **~10'dan ~27'ye** çıktı, distractor'lar ~3.5'te kaldı, precision 0.95 korundu.
2. Sorgu genişletici Türkçe terim üretirken beceriler grafta çoğunlukla İngilizce; salt sözcüksel eşleşme bariz eşdeğerleri bile kaçırıyordu. Ölçülen kosinüs değerlerine göre kalibre edilmiş anlamsal eşleşme katmanı eklendi ([`src/scoring/semantic.py`](../src/scoring/semantic.py)), ancak **bu benchmark ile faydası kanıtlanamadı**: gold küme sözcüksel tanımlı olduğu için lexical zaten yakalıyor. Katman ayrımı bozmadığı ve diller arası eşleşmeyi ilkesel olarak mümkün kıldığı için korundu.

Bu ölçümlerden sonra deterministik bileşenin final puana katkısı kaldırıldı ve
puanlama tamamen rubrik kısıtlı LLM'e devredildi. `src/scoring/deterministic.py`
dosyası **hâlâ kullanılıyor**, ama yalnızca deneyim yılı hesabı için —
puanlamada değil.

**Kabul edilen ödünç:** saf LLM puanlaması temperature 0'da bile tam
deterministik değildir; yakın puanlı adayların sıralaması çalıştırmalar arasında
hafif değişebilir. Eşit puana izin verilmesi bu etkiyi azaltır.
