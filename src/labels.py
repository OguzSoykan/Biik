from __future__ import annotations

# ---------------------------------------------------------------------------
# Node label sabitleri
# ---------------------------------------------------------------------------
NODE_ADAY = "Aday"
NODE_YETENEK = "Yetenek"
NODE_SIRKET = "Sirket"
NODE_POZISYON = "Pozisyon"
NODE_EGITIM = "Egitim"
NODE_SERTIFIKA = "Sertifika"
NODE_PROJE = "Proje"

ALL_NODE_LABELS = {
    NODE_ADAY,
    NODE_YETENEK,
    NODE_SIRKET,
    NODE_POZISYON,
    NODE_EGITIM,
    NODE_SERTIFIKA,
    NODE_PROJE,
}

# ---------------------------------------------------------------------------
# Relation type sabitleri
# ---------------------------------------------------------------------------
REL_SAHIP = "SAHIP"
REL_CALISTI = "CALISTI"
REL_POZISYONUNDA = "POZISYONUNDA"
REL_MEZUN = "MEZUN"
REL_TAMAMLADI = "TAMAMLADI"
REL_PROJEDE_YER_ALDI = "PROJEDE_YER_ALDI"
REL_KULLANDI = "KULLANDI"
# Aşama 1 genişletme — GraphRAG traversal için
REL_SERTIFIKA_KANITLAR = "SERTIFIKA_KANITLAR"      # Sertifika → Yetenek
REL_EGITIM_KAZANDIRDI = "EGITIM_KAZANDIRDI"        # Egitim → Yetenek
REL_POZISYON_GEREKTIRIYOR = "POZISYON_GEREKTIRIYOR" # Pozisyon → Yetenek
REL_PROJE_SIRKET = "PROJE_SIRKET"                  # Proje → Sirket
REL_POZISYON_SIRKET = "POZISYON_SIRKET"            # Pozisyon → Sirket

ALL_REL_TYPES = {
    REL_SAHIP,
    REL_CALISTI,
    REL_POZISYONUNDA,
    REL_MEZUN,
    REL_TAMAMLADI,
    REL_PROJEDE_YER_ALDI,
    REL_KULLANDI,
    REL_SERTIFIKA_KANITLAR,
    REL_EGITIM_KAZANDIRDI,
    REL_POZISYON_GEREKTIRIYOR,
    REL_PROJE_SIRKET,
    REL_POZISYON_SIRKET,
}

# ---------------------------------------------------------------------------
# ID prefix kuralları — label ↔ prefix eşleşmesi (CLAUDE.md "ID Formatı")
# ---------------------------------------------------------------------------
LABEL_ID_PREFIX: dict[str, str] = {
    NODE_ADAY: "aday",
    NODE_YETENEK: "skill",
    NODE_SIRKET: "sirket",
    NODE_POZISYON: "pozisyon",
    NODE_EGITIM: "egitim",
    NODE_SERTIFIKA: "sertifika",
    NODE_PROJE: "proje",
}

# LLM'in sık ürettiği yanlış prefix'ler → doğru prefix
PREFIX_ALIASES: dict[str, str] = {
    "yetenek": "skill",
}

# ---------------------------------------------------------------------------
# İlişki uç-nokta kuralları — type → (source_label, target_label)
# CLAUDE.md "Relation Tipleri ve Yönleri" tablosunun kod karşılığı
# ---------------------------------------------------------------------------
REL_ENDPOINTS: dict[str, tuple[str, str]] = {
    REL_SAHIP: (NODE_ADAY, NODE_YETENEK),
    REL_CALISTI: (NODE_ADAY, NODE_SIRKET),
    REL_POZISYONUNDA: (NODE_ADAY, NODE_POZISYON),
    REL_MEZUN: (NODE_ADAY, NODE_EGITIM),
    REL_TAMAMLADI: (NODE_ADAY, NODE_SERTIFIKA),
    REL_PROJEDE_YER_ALDI: (NODE_ADAY, NODE_PROJE),
    REL_KULLANDI: (NODE_PROJE, NODE_YETENEK),
    REL_SERTIFIKA_KANITLAR: (NODE_SERTIFIKA, NODE_YETENEK),
    REL_EGITIM_KAZANDIRDI: (NODE_EGITIM, NODE_YETENEK),
    REL_POZISYON_GEREKTIRIYOR: (NODE_POZISYON, NODE_YETENEK),
    REL_PROJE_SIRKET: (NODE_PROJE, NODE_SIRKET),
    REL_POZISYON_SIRKET: (NODE_POZISYON, NODE_SIRKET),
}

# ---------------------------------------------------------------------------
# Label bazlı zorunlu property'ler (CLAUDE.md "Node Tipleri" tablosu)
# ---------------------------------------------------------------------------
REQUIRED_PROPS: dict[str, tuple[str, ...]] = {
    NODE_ADAY: ("name",),
    NODE_YETENEK: ("name",),
    NODE_SIRKET: ("name",),
    NODE_POZISYON: ("name",),
    NODE_EGITIM: ("derece",),
    NODE_SERTIFIKA: ("name",),
    NODE_PROJE: ("name",),
}

# Label bazlı opsiyonel property'ler (şema dokümantasyonu ve text2cypher için)
OPTIONAL_PROPS: dict[str, tuple[str, ...]] = {
    NODE_ADAY: (),
    NODE_YETENEK: (),
    NODE_SIRKET: (),
    NODE_POZISYON: (),
    NODE_EGITIM: ("kurum", "yil"),
    NODE_SERTIFIKA: ("yil",),
    NODE_PROJE: ("aciklama",),
}

# İlişki bazlı property'ler (CLAUDE.md "Relation Tipleri" tablosu)
REL_PROPS: dict[str, tuple[str, ...]] = {
    REL_SAHIP: ("seviye", "sure_yil"),
    REL_CALISTI: ("rol", "baslangic", "bitis"),
    REL_POZISYONUNDA: ("baslangic", "bitis"),
    REL_MEZUN: ("derece", "mezuniyet_yili"),
    REL_TAMAMLADI: ("yil",),
    REL_PROJEDE_YER_ALDI: ("rol",),
    REL_KULLANDI: (),
    REL_SERTIFIKA_KANITLAR: (),
    REL_EGITIM_KAZANDIRDI: (),
    REL_POZISYON_GEREKTIRIYOR: (),
    REL_PROJE_SIRKET: (),
    REL_POZISYON_SIRKET: (),
}

# SAHIP.seviye için izin verilen değerler
SEVIYE_VALUES = {"novice", "intermediate", "expert"}

# ---------------------------------------------------------------------------
# Sistem seviyesi node/ilişkiler — CV extraction ŞEMASINA DAHİL DEĞİLDİR
# (ALL_NODE_LABELS/ALL_REL_TYPES dışında tutulur; LLM bunları üretemez)
# ---------------------------------------------------------------------------
NODE_GERIBILDIRIM = "GeriBildirim"   # HR kullanıcısının 👍/👎 geri bildirimi
REL_HAKKINDA = "HAKKINDA"            # GeriBildirim → Aday

# ---------------------------------------------------------------------------
# Embedding label'ları — openai_embedder ve memgraph_writer ortak kaynağı
# ---------------------------------------------------------------------------
EMBEDDABLE_LABELS = {
    NODE_YETENEK,
    NODE_SIRKET,
    NODE_POZISYON,
    NODE_EGITIM,
    NODE_SERTIFIKA,
    NODE_PROJE,
}

# Memgraph'ta vector index açılacak label'lar (EMBEDDABLE_LABELS ile aynı)
VECTOR_INDEX_LABELS = EMBEDDABLE_LABELS
