"""Kullanicinin kendi gercek fotograflarinda yanlis alarm olcumu.

Fotograflari kendi_fotograflarim/ klasorune koyun (WhatsApp/Telegram'dan indirilmis surumler
icin alt klasor acilabilir: kendi_fotograflarim/whatsapp/ gibi).
Kullanim:  python src/evaluate_own.py
Cikti:  kendi_fotograflarim/sonuclar.csv (klasorun tamami depoya GIRMEZ)
"""
import csv

from analyze import analyze, load_models
from models_info import MODELS, ROOT, load_thresholds

EXTS = {".jpg", ".jpeg", ".png", ".webp"}

FOLDER = ROOT / "kendi_fotograflarim"


def main():
    files = sorted(p for p in FOLDER.rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        print("Klasor bos:", FOLDER, "(HEIC desteklenmez; jpg, png ya da webp olmali)")
        return
    thr, models = load_thresholds(), load_models()
    rows, counts = [], {}
    for path in files:
        group = path.parent.relative_to(FOLDER).as_posix()
        r = analyze(path, models, thr)
        verdict = r.get("karar", r.get("hata"))
        counts.setdefault(group, {}).setdefault(verdict, 0)
        counts[group][verdict] += 1
        rows.append([path.relative_to(FOLDER).as_posix(), verdict,
                     *(round(r["skorlar"][m], 5) if "skorlar" in r else "" for m in MODELS),
                     r.get("kaynak", {}).get("yz") or ""])
    with open(FOLDER / "sonuclar.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dosya", "karar", *MODELS, "yapay_zeka_kaydi"])
        w.writerows(rows)
    for group, c in counts.items():
        print(f"{'(ana klasor)' if group == '.' else group}: toplam={sum(c.values())} {c}")


if __name__ == "__main__":
    main()
