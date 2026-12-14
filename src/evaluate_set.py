"""testset'in bir surumunde (original / whatsapp / telegram) dedektor olcumu.

Kullanim:  python src/evaluate_set.py [--model effnb4] original whatsapp telegram
Cikti:  results/[effnb4_]testset_<surum>.csv ve AUC / dogruluk ozeti
"""
import csv
import sys

import cv2
from sklearn.metrics import roc_auc_score

from detector import load_model, predict
from faces import ROOT, crop_face
from match_platform import EXTS, read


def main(versions):
    arch = "xception"
    if versions[0] == "--model":
        arch, versions = versions[1], versions[2:]
    prefix = "" if arch == "xception" else f"{arch}_"
    ts = ROOT / "testset"
    meta = {r["id"]: r for r in csv.DictReader(open(ts / "manifest.csv", encoding="utf-8"))}
    model = load_model(arch)
    (ROOT / "results").mkdir(exist_ok=True)
    for ver in versions:
        out = ROOT / "data_crops" / "testset" / ver
        out.mkdir(parents=True, exist_ok=True)
        ids, crops, noface = [], [], []
        for f in sorted(p for p in (ts / ver).iterdir() if p.suffix.lower() in EXTS):
            face = crop_face(read(f))
            if face is None:
                noface.append(f.stem)
                continue
            c = out / f"{f.stem}.png"
            cv2.imencode(".png", face)[1].tofile(c)
            ids.append(f.stem)
            crops.append(str(c))
        probs = predict(model, crops)
        with open(ROOT / "results" / f"{prefix}testset_{ver}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "source", "label", "p_fake"])
            for i, p in zip(ids, probs):
                w.writerow([i, meta[i]["source"], meta[i]["label"], round(p, 5)])
        print(f"== {arch} {ver}: {len(ids)} gorsel, yuz bulunamayan: {noface}")
        for src in ("ffpp", "celebdf", None):
            sel = [(int(meta[i]["label"]), p) for i, p in zip(ids, probs) if src in (None, meta[i]["source"])]
            y, p = zip(*sel)
            acc = sum((q > 0.5) == bool(t) for t, q in sel) / len(sel)
            tpr = sum(q > 0.5 for t, q in sel if t) / sum(y)
            fpr = sum(q > 0.5 for t, q in sel if not t) / (len(y) - sum(y))
            print(f"  {src or 'tumu':8s} n={len(y):3d} AUC={roc_auc_score(y, p):.4f} dogruluk={acc:.4f} "
                  f"sahte_yakalama={tpr:.3f} yanlis_alarm={fpr:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
