# Aday Skorlama: Deterministik Çekirdek + Nedensellik

Skor artık LLM tahmini değildir. Aynı aday + aynı sorgu → **her çağrıda aynı
puan**, ve her puanın gerekçesi graph kenarlarına dayanan kanıt satırlarıyla
açıklanır. LLM'in tek görevi anlatı üretmektir (özet, güçlü yönler, eksikler,
öneri) — **skora dokunamaz**.

**Kod:** [`src/scoring/deterministic.py`](../src/scoring/deterministic.py) (saf matematik)
· [`src/candidate_scorer.py`](../src/candidate_scorer.py) (hibrit orkestrasyon)

---

## Akış

```mermaid
flowchart LR
    Q["Sorgu"] --> E["QueryExpander.expand\n(LLM — sorgu başına 1 kez)"]
    E --> R["Requirements\n{skills, positions, min_years}"]
    G["GraphRetriever\naday bağlamı"] --> S
    R --> S["score_candidate\nDETERMİNİSTİK"]
    S --> D["{score, breakdown,\nevidence, unverified}"]
    D --> N["LLM anlatı\n(ozet/guclu/eksik/oneri)"]
    N --> O["API cevabı"]
    D -- "LLM hata verirse\nskor yine döner" --> O
```

`min_years` sorgudan regex ile çıkarılır (`"5 yıl"`, `"en az 3 yıllık"`);
skill/pozisyon listeleri expander çıktısından gelir. Expander LLM'i çökerse
gereksinimler boş kalır ama hat çalışmaya devam eder.

---

## Formül

```
score = 100 × Σ(ağırlık_i × alt_skor_i) / Σ(ağırlık_i)    (uygulanabilir bileşenler üzerinden)
```

| Bileşen | Ağırlık | Nasıl hesaplanır | Gerekçe |
|---|---|---|---|
| `skill_match` | 0.40 | İstenen her skill için adaydaki en iyi eşleşme: tam=1.0, kısmi (substring / Jaccard≥0.5 token kesişimi)=0.7. Eşleşme `SAHIP.seviye` çarpanıyla (novice 0.5 / intermediate 0.75 / expert 1.0, veri yoksa 0.75) ve `sure_yil` çarpanıyla (min(1, 0.7+0.1×yıl)) ölçeklenir. Ortalaması alınır. | Teknik uyum ana sinyaldir |
| `position_match` | 0.25 | İstenen pozisyonlar ↔ adayın `POZISYONUNDA` geçmişi, en iyi eşleşme | Rol deneyimi ikinci sinyal |
| `evidence_bonus` | 0.15 | Eşleşen skill'lerin kaçı `KULLANDI` / `SERTIFIKA_KANITLAR` / `EGITIM_KAZANDIRDI` kenarlarıyla destekli (destekli/eşleşen oranı) | CV'de "bilirim" demek ile projede kullanmış olmak aynı değildir |
| `experience_match` | 0.20 | Sorguda yıl kriteri varsa: `CALISTI` baslangic/bitis yıllarından toplam deneyim / istenen yıl (üst sınır 1.0) | Süre kriteri açık istekse ölçülür |

**Null-aware yeniden normalizasyon:** Bir bileşen uygulanamıyorsa (sorguda yıl
kriteri yok; yıl kriteri var ama CV'de tarih verisi yok) o bileşen paydan ve
paydadan **düşer** — aday cezalandırılmaz. Doğrulanamayan kriter `unverified`
listesine yazılır: `"Minimum 5 yıl deneyim kriteri CV'de doğrulanamadı"`.
Testle garanti edilir: kriter doğrulanamadığında skor, kriter hiç olmasaydı
çıkacak skorla aynıdır.

Jenerik token koruması: "Embedded Engineer" ↔ "Backend Engineer" yalnızca
"Engineer" ortak diye eşleşmez (Jaccard 1/3 < 0.5).

---

## Nedensellik (evidence) örneği

```json
{
  "score": 84,
  "breakdown": {
    "skill_match": 1.0,
    "position_match": 0.7,
    "evidence_bonus": 1.0,
    "experience_match": null
  },
  "evidence": [
    "Python: SAHIP(expert) + KULLANDI(proje_api) + EGITIM_KAZANDIRDI(egitim_itu)",
    "Backend Engineer: POZISYONUNDA (aranan: Backend Developer)"
  ],
  "unverified": []
}
```

Her evidence satırı bir graph yoludur: hangi kenar(lar) bu puanı ürettiyse
adı geçer. HR kullanıcısı "neden 84?" sorusunun cevabını satır satır görür.

---

## LLM'in Sınırı

`CandidateScorer._narrative` LLM'e profili **ve** deterministik dökümü verir;
sistem promptu açıkça "puanı sen vermeyeceksin" der. LLM çıktısından yalnızca
`ozet / guclu_yonler / eksikler / oneri` alanları alınır. LLM çağrısı
başarısız olursa skor ve kanıtlar yine döner; anlatı alanları boş kalır,
`unverified` notları `eksikler`e taşınır.

## Test

```bash
python -m pytest tests/test_scoring.py -v
```

Kapsam: determinizm (aynı girdi → aynı çıktı), seviye ve kanıt bonusunun yönü,
yıl kriterinin karşılanma/kısmi/doğrulanamama durumları, boş gereksinim (12 test).

## Feedback Adjustment

Bkz. [feedback-loop.md](feedback-loop.md) — benzer sorgulardaki 👍/👎 geri
bildirimleri skoru en fazla ±5 puan oynatır.
