"""Pilot: platform isleme oncesi/sonrasi gorsel karsilastirmasi (H1 on calismasi).

Kullanim:
    python platform_compare.py original whatsapp telegram
Klasor yapisi:
    original/   -> orijinal gorseller (ornek: 01.jpg)
    whatsapp/   -> ayni gorselin WhatsApp'tan gecmis hali (ayni dosya adi, uzanti farkli olabilir)
    telegram/   -> ayni gorselin Telegram'dan gecmis hali
Cikti: results.csv ve ekrana tablo (boyut, cozunurluk, tahmini JPEG kalitesi, EXIF).
"""
import csv
import sys
from pathlib import Path

from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Standart JPEG luminance kuantizasyon tablosu (kalite 50 referansi)
STD_LUM = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]


def estimate_quality(img):
    """Kuantizasyon tablosundan yaklasik JPEG kalitesi (sadece JPEG icin)."""
    q = getattr(img, "quantization", None)
    if not q or 0 not in q:
        return ""
    table = q[0]
    if len(table) != 64:
        return ""
    best, best_err = None, None
    for quality in range(1, 101):
        s = 5000 / quality if quality < 50 else 200 - 2 * quality
        ref = [max(1, min(255, (v * s + 50) // 100)) for v in STD_LUM]
        # tablo zigzag sirasinda gelir; toplam mutlak farki yeterli yaklasik olcudur
        err = abs(sum(ref) - sum(table))
        if best_err is None or err < best_err:
            best, best_err = quality, err
    return best


def info(path):
    if path is None:
        return {"boyut_kb": "", "cozunurluk": "", "format": "", "kalite": "", "exif": ""}
    with Image.open(path) as im:
        exif = im.getexif()
        return {
            "boyut_kb": round(path.stat().st_size / 1024, 1),
            "cozunurluk": f"{im.width}x{im.height}",
            "format": im.format,
            "kalite": estimate_quality(im) if im.format == "JPEG" else "",
            "exif": f"{len(exif)} etiket" if len(exif) else "yok",
        }


def index(folder):
    return {p.stem: p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS}


def main(orig_dir, *platform_dirs):
    orig = index(orig_dir)
    plats = {Path(d).name: index(d) for d in platform_dirs}
    rows = []
    for stem, p in sorted(orig.items()):
        for name, files in [("original", {stem: p})] + list(plats.items()):
            f = files.get(stem)
            rows.append({"gorsel": stem, "kaynak": name, **info(f)})
    cols = ["gorsel", "kaynak", "boyut_kb", "cozunurluk", "format", "kalite", "exif"]
    with open("results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))
    print("\nresults.csv yazildi.")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(*sys.argv[1:])
