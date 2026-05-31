"""
Tüm CV'leri data/ üzerinden baştan işler: extract → embed → write

Çalıştırma:
  python reprocess_all.py           # yeni olanları ekle
  python reprocess_all.py --force   # hepsini yeniden extract et

Kaynak seçim kuralı (per CV):
  - cv (N)_annotated.json varsa → onu kullan (daha zengin veri)
  - sadece cv (N).json varsa → onu kullan
  - her orijinal CV yalnızca bir kez işlenir (duplikat koruması)
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# job_id prefix'ini soyar: "0200b191_cv (1).json" → "cv (1).json"
_PREFIX_RE = re.compile(r"^[0-9a-f]{8}_(.+)$")


# ---------------------------------------------------------------------------
# Kaynak dosya seçimi
# ---------------------------------------------------------------------------

def _original_name(filename: str) -> str:
    m = _PREFIX_RE.match(filename)
    return m.group(1) if m else filename


def collect_source_files() -> list[Path]:
    """
    data/ içindeki tüm JSON'ları tarar.
    Her özgün CV için: annotated versiyonu plain'e tercih eder.
    job_id prefix'li ve prefix'siz duplikatları eler.
    Boş metin içerenleri atlar.
    """
    all_files = sorted(DATA_DIR.glob("*.json"), key=lambda p: p.name)

    # Orijinal isim → (path, is_annotated) — annotated gelirse kazanır
    candidates: dict[str, tuple[Path, bool]] = {}

    for f in all_files:
        original = _original_name(f.name)
        # Orijinal isim bazında "plain stem" hesapla
        # "cv (1)_annotated.json" → base_stem = "cv (1)"
        # "cv (1).json"          → base_stem = "cv (1)"
        stem_without_annotated = original.replace("_annotated.json", ".json")
        is_annotated = "_annotated" in original

        existing = candidates.get(stem_without_annotated)
        if existing is None:
            candidates[stem_without_annotated] = (f, is_annotated)
        elif is_annotated and not existing[1]:
            # Annotated geldi, eskisini (plain) yenisiyle değiştir
            candidates[stem_without_annotated] = (f, is_annotated)

    # Boş metin kontrolü
    valid: list[Path] = []
    for path, _ in candidates.values():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("text", "").strip():
                valid.append(path)
            else:
                logger.warning("Boş metin, atlanıyor: %s", path.name)
        except Exception as e:
            logger.warning("Okunamadı, atlanıyor: %s — %s", path.name, e)

    return sorted(valid, key=lambda p: p.name)


# ---------------------------------------------------------------------------
# Pipeline adımları
# ---------------------------------------------------------------------------

def _parse_wait(error_str: str) -> float:
    """Groq hata mesajından bekleme süresini saniye olarak çeker."""
    import re as _re
    m = _re.search(r"try again in\s+(\d+)m([\d.]+)s", error_str)
    if m:
        return float(m.group(1)) * 60 + float(m.group(2)) + 10
    m = _re.search(r"try again in\s+([\d.]+)s", error_str)
    if m:
        return float(m.group(1)) + 5
    return 120.0


def do_extract(data_path: Path, extractor, force: bool = False) -> str:
    stem = data_path.stem.replace("_annotated", "")
    output_path = OUTPUT_DIR / f"{stem}_graph.json"

    if not force and output_path.exists():
        logger.info("  [extract] Atlandı (zaten var): %s", output_path.name)
        return output_path.name

    data = json.loads(data_path.read_text(encoding="utf-8"))
    text = data.get("text", "")
    annotations = data.get("annotations", [])

    # TPD (günlük token limiti) gelirse doğru süre bekle, bir kez daha dene
    for attempt in range(2):
        try:
            graph_data = extractor.extract(text, annotations)
            break
        except Exception as exc:
            exc_str = str(exc)
            if "429" in exc_str and attempt == 0:
                wait = _parse_wait(exc_str)
                logger.warning("  [extract] Rate limit — %.0fs bekleniyor (~%.1f dk)…",
                               wait, wait / 60)
                remaining = wait
                while remaining > 0:
                    chunk = min(30, remaining)
                    time.sleep(chunk)
                    remaining -= chunk
                    if remaining > 0:
                        logger.info("    … %.0fs kaldı", remaining)
            else:
                raise
    else:
        raise RuntimeError("Extract 2 denemede başarısız")

    output_path.write_text(
        json.dumps(graph_data.model_dump(), indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("  [extract] OK → %s  (%d entity, %d rel)",
                output_path.name,
                len(graph_data.entities),
                len(graph_data.relationships))
    return output_path.name


def do_embed(output_filename: str, embedder) -> None:
    from api.routes.embed import _already_embedded
    from src.schema import GraphData

    src = OUTPUT_DIR / output_filename
    graph_data = GraphData.model_validate_json(src.read_text(encoding="utf-8"))

    if _already_embedded(graph_data):
        logger.info("  [embed] Atlandı (zaten embed edilmiş)")
        return

    graph_data = embedder.embed(graph_data)
    src.write_text(
        json.dumps(graph_data.model_dump(), indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("  [embed] OK")


def do_write(output_filename: str, writer) -> None:
    from src.schema import GraphData

    src = OUTPUT_DIR / output_filename
    sentinel = OUTPUT_DIR / (Path(output_filename).stem + ".written")

    if sentinel.exists():
        logger.info("  [write] Atlandı (sentinel var)")
        return

    graph_data = GraphData.model_validate_json(src.read_text(encoding="utf-8"))
    writer.write(graph_data, output_filename)
    sentinel.touch()
    logger.info("  [write] OK")


# ---------------------------------------------------------------------------
# Ana döngü
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="CV'leri yeniden işle")
    parser.add_argument("--force", action="store_true",
                        help="Mevcut output dosyalarının üzerine yaz (yeniden extract)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Sadece işlenecek dosyaları listele, işlem yapma")
    args = parser.parse_args()

    source_files = collect_source_files()

    if args.dry_run:
        logger.info("--- DRY RUN: %d dosya işlenecek ---", len(source_files))
        for f in source_files:
            logger.info("  %s", f.name)
        return

    logger.info("İşlenecek benzersiz CV sayısı: %d", len(source_files))
    if args.force:
        logger.info("--force aktif: mevcut output dosyaları yeniden yazılacak")

    from src.openai_extractor import OpenAIExtractor as GroqExtractor
    from src.openai_embedder import OpenAIEmbedder
    from src.memgraph_writer import MemgraphWriter

    extractor = GroqExtractor()
    embedder = OpenAIEmbedder()
    writer = MemgraphWriter()

    success = failed = 0

    for i, data_path in enumerate(source_files, 1):
        logger.info("[%d/%d] %s", i, len(source_files), data_path.name)

        try:
            output_filename = do_extract(data_path, extractor, force=args.force)
            do_embed(output_filename, embedder)
            do_write(output_filename, writer)
            success += 1
        except Exception as exc:
            logger.error("  HATA: %s — atlanıyor.", exc)
            failed += 1
            time.sleep(2)

    writer.close()
    logger.info("=" * 40)
    logger.info("Tamamlandı. Başarılı: %d / %d  |  Hatalı: %d",
                success, len(source_files), failed)
    logger.info("Sonraki adım: POST /reindex (Node2Vec)")


if __name__ == "__main__":
    main()
