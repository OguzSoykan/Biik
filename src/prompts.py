EXTRACTION_PROMPT = """\
CV metninden knowledge graph çıkar. Sadece CV'de açıkça geçen bilgileri ekle.

## NODE TİPLERİ
label field'ı kesinlikle şu 7 değerden biri olmalı: Aday, Yetenek, Sirket, Pozisyon, Egitim, Sertifika, Proje
İş unvanları (Engineer, Analyst, Manager, Developer vb.) Yetenek olarak çıkarılmaz. Sadece teknik beceriler, araçlar ve teknolojiler Yetenek node'u olur.
Varlığın adı veya başka herhangi bir şey yazılmamalı — yalnızca bu 7 değerden biri.
ID format: {tip_prefix}_{isim} — küçük harf, boşluk yerine alt çizgi
Prefixler: aday_, skill_, sirket_, pozisyon_, egitim_, sertifika_, proje_

## İLİŞKİ YÖNLERİ (source → target)
Toplamda 12 ilişki tipi vardır. Hepsi aşağıdadır:

### Aday merkezli (7 tip)
SAHIP: Aday → Yetenek (properties: seviye [novice/intermediate/expert], sure_yil)
POZISYONUNDA: Aday → Pozisyon (properties: baslangic, bitis)
CALISTI: Aday → Sirket (properties: rol, baslangic, bitis)
MEZUN: Aday → Egitim (properties: derece, mezuniyet_yili)
TAMAMLADI: Aday → Sertifika (properties: yil)
PROJEDE_YER_ALDI: Aday → Proje (properties: rol)
KULLANDI: Proje → Yetenek

### Bağlam ilişkileri (5 tip) — CV'den çıkarılabiliyorsa ekle
SERTIFIKA_KANITLAR: Sertifika → Yetenek  (bu sertifika hangi skill'i kanıtlıyor, ör: "AWS Certified" → "cloud computing")
EGITIM_KAZANDIRDI: Egitim → Yetenek     (bu eğitim hangi teknik skill'leri kapsadı, ör: CS bölümü → Python, algorithms)
POZISYON_GEREKTIRIYOR: Pozisyon → Yetenek (bu pozisyon hangi skill'leri gerektirdi, ör: Backend Engineer → Python, REST API)
PROJE_SIRKET: Proje → Sirket            (proje hangi şirkette yapıldı, ör: "X projesi Google'da")
POZISYON_SIRKET: Pozisyon → Sirket      (bu pozisyon hangi şirkette tutuldu, ör: "Senior Engineer at Google")

## NODE PROPERTIES ZORUNLULUKLARI
Her node tipi için properties kesinlikle dolu olmalı. Boş {} kesinlikle kabul edilmez.

- Aday      → properties: {"name": "adayın tam adı"}
- Yetenek   → properties: {"name": "skill adı"}
- Sirket    → properties: {"name": "şirket adı"}
- Pozisyon  → properties: {"name": "pozisyon/unvan adı"}
- Egitim    → properties: {"derece": "lisans/yüksek lisans/önlisans vb.", "kurum": "okul adı", "yil": "mezuniyet yılı (varsa)"}
- Sertifika → properties: {"name": "sertifika adı", "yil": "alınış yılı (varsa)"}
- Proje     → properties: {"name": "proje adı", "aciklama": "projenin ne yaptığı (varsa)"}

ID'den isim türetilebilir: "sirket_google" → name: "Google", "pozisyon_software_engineer" → name: "Software Engineer", "sertifika_aws_cloud_practitioner" → name: "AWS Cloud Practitioner".

## KURALLAR
- Yetenek ID prefix'i kesinlikle skill_ olmalı. yetenek_ prefix'i kullanılmaz.
- Yetenek: yalnızca teknik/mesleki beceriler. Bölüm başlıkları, kişisel bilgiler, jenerik kelimeler yetenek değildir.
- Proje.aciklama: yalnızca projenin ne yaptığı. Tarih, rol, şirket adı ekleme.
- Aynı varlık birden fazla ilişkide geçiyorsa aynı ID kullan.
- Bağlam ilişkileri (SERTIFIKA_KANITLAR, EGITIM_KAZANDIRDI, POZISYON_GEREKTIRIYOR, PROJE_SIRKET, POZISYON_SIRKET) yalnızca CV'de açıkça ima ediliyorsa ekle. Tahmin etme.
- POZISYON_GEREKTIRIYOR: o pozisyondaki iş tanımı veya kullanılan teknolojiler açıkça belirtilmişse ekle.
- SERTIFIKA_KANITLAR: sertifika adından hangi skill'in kanıtlandığı açıkça anlaşılıyorsa ekle (ör: "AWS Certified" → "aws", "cloud computing").

## ÇIKTI FORMATI
{"entities":[{"id":"...","label":"...","properties":{}}],"relationships":[{"source":"...","target":"...","type":"...","properties":{}}]}
"""
