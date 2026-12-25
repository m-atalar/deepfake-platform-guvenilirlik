"""Uygulamanin kendi hattinin (ONNX + YuNet hizalama) gercek platform ciktilarindaki karnesi.

Arayuzdeki "bu karar ne kadar guvenilir" bolumu ve skor dagilimlari buradan gelir. Esikler degistirilmedi.
Kullanim:  python src/evaluate_app.py original|whatsapp|telegram   (ucu ayni anda calistirilabilir)
           python src/evaluate_app.py birlestir
Cikti:  results/uygulama_<set>.csv, results/uygulama_karnesi.json
"""
import csv
import json
import sys

import cv2
import numpy as np

from analyze import analyze, load_models
from models_info import MODELS, ROOT, load_thresholds

SETS = ("original", "whatsapp", "telegram")
RESULTS = ROOT / "results"
BINS = 20


def run(kind):
    cv2.setNumThreads(4)
    thr, models = load_thresholds(), load_models()
    files = {p.stem: p for p in (ROOT / "testset" / kind).iterdir()}
    with open(RESULTS / f"uygulama_{kind}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "source", "label", *MODELS, "karar"])
        for r in csv.DictReader(open(ROOT / "testset" / "manifest.csv", encoding="utf-8")):
            a = analyze(files[r["id"]], models, thr)
            w.writerow([r["id"], r["source"], r["label"], *(round(a["skorlar"][m], 5) if "skorlar" in a else "" for m in MODELS),
                        a.get("karar", a.get("hata"))])


def auc(y, p):
    fake, real = p[y == 1], p[y == 0]
    return float(((fake[:, None] > real).mean() + (fake[:, None] == real).mean() / 2))


def merge():
    out = {"karne": {}, "karne_kaynak": {}, "dagilim": {}, "auc": {}}
    for kind in SETS:
        rows = [r for r in csv.DictReader(open(RESULTS / f"uygulama_{kind}.csv", encoding="utf-8"))]
        assert len(rows) == 300 and all(r["xception"] for r in rows), kind
        y = np.array([int(r["label"]) for r in rows])

        def card(sub):
            return {n: {k: sum(r["karar"] == k and r["label"] == lab for r in sub) for k in ("sahte", "emin degilim", "gercek")}
                    for n, lab in (("gercek", "0"), ("sahte", "1"))}

        out["karne"][kind] = card(rows)
        out["karne_kaynak"][kind] = {s: card([r for r in rows if r["source"] == s]) for s in ("ffpp", "celebdf")}
        for m in MODELS:
            p = np.array([float(r[m]) for r in rows])
            out["auc"].setdefault(m, {})[kind] = round(auc(y, p), 3)
            out["dagilim"].setdefault(m, {})[kind] = {
                n: np.histogram(p[y == lab], bins=BINS, range=(0, 1))[0].tolist() for n, lab in (("gercek", 0), ("sahte", 1))}
    (RESULTS / "uygulama_karnesi.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("karne", "karne_kaynak", "auc")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    merge() if sys.argv[1] == "birlestir" else run(sys.argv[1])
