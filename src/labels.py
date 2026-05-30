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
# Embedding label'ları — openai_embedder ve memgraph_writer ortak kaynağı
# ---------------------------------------------------------------------------
EMBEDDABLE_LABELS = {
    NODE_YETENEK,
    NODE_SIRKET,
    NODE_POZISYON,
    NODE_EGITIM,
    NODE_PROJE,
}

# Memgraph'ta vector index açılacak label'lar (EMBEDDABLE_LABELS ile aynı)
VECTOR_INDEX_LABELS = EMBEDDABLE_LABELS
