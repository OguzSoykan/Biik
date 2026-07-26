"""
output/*_graph.json dosyalarını graph_validator'dan geçirip rapor çıkarır.

Kullanım:
    python scripts/validate_outputs.py            # özet
    python scripts/validate_outputs.py --verbose  # dosya bazlı hata/uyarı detayı
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph_validator import validate_and_normalize  # noqa: E402

OUTPUT_DIR = Path("output")


def main(verbose: bool = False) -> int:
    files = sorted(OUTPUT_DIR.glob("*_graph.json"))
    if not files:
        print(f"'{OUTPUT_DIR}/' altında *_graph.json bulunamadı.")
        return 1

    clean = with_warnings = with_errors = broken = 0
    error_kinds: Counter[str] = Counter()

    for path in files:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            broken += 1
            print(f"[BOZUK JSON] {path.name}: {exc}")
            continue

        _, report = validate_and_normalize(raw)
        if report.errors:
            with_errors += 1
            for e in report.errors:
                error_kinds[e.split(":")[0]] += 1
            if verbose:
                print(f"\n[HATA] {path.name} — {report.summary()}")
                for e in report.errors:
                    print(f"    ✗ {e}")
                for w in report.warnings:
                    print(f"    ⚠ {w}")
        elif report.warnings:
            with_warnings += 1
            if verbose:
                print(f"\n[UYARI] {path.name} — {len(report.warnings)} uyarı (otomatik düzeltilebilir)")
                for w in report.warnings:
                    print(f"    ⚠ {w}")
        else:
            clean += 1

    print("\n" + "=" * 60)
    print(f"Toplam dosya          : {len(files)}")
    print(f"Temiz                 : {clean}")
    print(f"Uyarılı (düzeltilir)  : {with_warnings}")
    print(f"Hatalı (düzeltilemez) : {with_errors}")
    print(f"Bozuk JSON            : {broken}")
    if error_kinds:
        print("\nEn sık hata türleri:")
        for kind, count in error_kinds.most_common(10):
            print(f"  {count:4d}  {kind}")
    return 0


if __name__ == "__main__":
    sys.exit(main(verbose="--verbose" in sys.argv))
