"""results/ altindaki testset skorlarindan %95 guven araliklari (grup bazli, eslestirilmis bootstrap).

Ayni video cifti / ayni kisiden gelen kareler bagimsiz sayilmaz: yeniden ornekleme gruplar uzerinden.
Kullanim:  python src/compare_stats.py            (300 gorsel; original/whatsapp/telegram)
           python src/compare_stats.py zincir     (100 gorsellik zincirleme alt kumesi)
Cikti:  results/istatistik.csv  ya da  results/istatistik_zincir.csv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
N_BOOT = 2000
SEED = 42
MODELS = {"xception": "", "effnb4": "effnb4_"}
VERSIONS = ("original", "whatsapp", "telegram")
CHAIN = ("zincir_wa_wa", "zincir_wa_tg", "zincir_tg_wa")


def group_of(row, ffpp_pair):
    stem = Path(row["video"]).stem
    if row["source"] == "ffpp":
        return "ff" + ffpp_pair[stem.split("_")[0]]
    if stem.startswith("id"):
        return "cd" + stem.split("_")[0]
    return "yt" + stem


def metrics(y, p):
    fake = p > 0.5
    return np.array([roc_auc_score(y, p), (fake == y).mean(), fake[y == 1].mean(), fake[y == 0].mean()])


NAMES = ("auc", "dogruluk", "sahte_yakalama", "yanlis_alarm")


def main():
    pairs = json.loads((ROOT / "models" / "ffpp_test.json").read_text())
    ffpp_pair = {v: a for a, b in pairs for v in (a, b)}
    meta = list(csv.DictReader(open(ROOT / "testset" / "manifest.csv", encoding="utf-8")))
    chain = sys.argv[1:] == ["zincir"]
    versions = VERSIONS + CHAIN if chain else VERSIONS
    if chain:
        keep = set((ROOT / "testset" / "zincir_idler.csv").read_text().split()[1:])
        meta = [r for r in meta if r["id"] in keep]
    ids = [r["id"] for r in meta]
    y = np.array([int(r["label"]) for r in meta])
    source = np.array([r["source"] for r in meta])
    group = np.array([group_of(r, ffpp_pair) for r in meta])

    scores = {}
    for model, prefix in MODELS.items():
        for ver in versions:
            path = ROOT / "results" / f"{prefix}testset_{ver}.csv"
            p = {r["id"]: float(r["p_fake"]) for r in csv.DictReader(open(path, encoding="utf-8"))}
            scores[model, ver] = np.array([p[i] for i in ids])

    rows = []
    for subset in ("tumu", "ffpp", "celebdf"):
        sel = np.arange(len(ids)) if subset == "tumu" else np.flatnonzero(source == subset)
        groups = [sel[group[sel] == g] for g in np.unique(group[sel])]
        rng = np.random.default_rng(SEED)
        samples = []
        for _ in range(N_BOOT):
            idx = np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
            samples.append({key: metrics(y[idx], s[idx]) for key, s in scores.items()})
        for model in MODELS:
            for ver in versions:
                point = metrics(y[sel], scores[model, ver][sel])
                boot = np.array([b[model, ver] for b in samples])
                delta = boot - np.array([b[model, "original"] for b in samples])
                base = metrics(y[sel], scores[model, "original"][sel])
                for k, name in enumerate(NAMES):
                    lo, hi = np.percentile(boot[:, k], [2.5, 97.5])
                    dlo, dhi = np.percentile(delta[:, k], [2.5, 97.5])
                    rows.append([subset, model, ver, name, len(sel), len(groups), round(point[k], 4),
                                 round(lo, 4), round(hi, 4), round(point[k] - base[k], 4),
                                 round(dlo, 4), round(dhi, 4)])

    with open(ROOT / "results" / ("istatistik_zincir.csv" if chain else "istatistik.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["altkume", "model", "surum", "olcu", "n", "grup", "deger", "alt", "ust",
                    "fark_orijinale_gore", "fark_alt", "fark_ust"])
        w.writerows(rows)
    for r in rows:
        if r[3] in ("auc", "yanlis_alarm"):
            line = f"{r[0]:8s} {r[1]:8s} {r[2]:13s} {r[3]:13s} {r[6]:.3f} [{r[7]:.3f}, {r[8]:.3f}]"
            if r[2] != "original":
                line += f"  fark {r[9]:+.3f} [{r[10]:+.3f}, {r[11]:+.3f}]"
            print(line + f"  (grup={r[5]})")


if __name__ == "__main__":
    main()
