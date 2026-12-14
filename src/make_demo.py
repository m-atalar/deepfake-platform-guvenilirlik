"""Sunum icin demo/ klasoru: her sonuc turunden ikiser ornek (WhatsApp'tan gecmis gorseller).

Ornekler sonuclara bakilarak SECILMISTIR; basari olcusu degildir.
"""
import csv
import shutil

from faces import ROOT
from reliability import MODELS, decide, thresholds

WANTED = {("1", "sahte"): "1_sahte_dogru", ("0", "gercek"): "2_gercek_dogru",
          ("0", "emin degilim"): "3_emin_degil_aslinda_gercek", ("1", "emin degilim"): "3_emin_degil_aslinda_sahte",
          ("1", "gercek"): "4_yaniliyor_aslinda_sahte"}
COUNT = 2


def main():
    thr = thresholds()
    scores = {m: {r["id"]: float(r["p_fake"]) for r in
                  csv.DictReader(open(ROOT / "results" / f"{p}testset_whatsapp.csv", encoding="utf-8"))}
              for m, p in MODELS.items()}
    meta = list(csv.DictReader(open(ROOT / "testset" / "manifest.csv", encoding="utf-8")))
    files = {p.stem: p for p in (ROOT / "testset" / "whatsapp").iterdir()}
    out = ROOT / "demo"
    out.mkdir(exist_ok=True)
    used = {}
    for r in meta:
        key = (r["label"], decide({m: scores[m][r["id"]] for m in MODELS}, thr))
        if key in WANTED and used.get(key, 0) < COUNT:
            used[key] = used.get(key, 0) + 1
            shutil.copy(files[r["id"]], out / f"{WANTED[key]}_{used[key]}{files[r['id']].suffix}")
    print(sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
