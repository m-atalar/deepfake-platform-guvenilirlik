"""Buyuk olcekli benzetim testi: FF++ test kareleri temiz / WhatsApp benzeri / Telegram benzeri.

300 gercek platform ciktisinin tamamlayicisidir; buradaki sikistirma TAKLITTIR (degrade.py).
Esikler dogrulama bolumunden (h4_esikler.json). Guven araliklari video cifti bazinda bootstrap.
Kullanim:  python src/evaluate_sim.py   (once prepare_sim.py)
Cikti:  results/benzetim_kare.csv, results/benzetim_ozet.csv
"""
import csv
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from awake import keep_awake
from compare_stats import N_BOOT, SEED
from faces import ROOT
from prepare_sim import CLASSES
from reliability import MODELS, thresholds

KINDS = ("clean", "wa", "tg")


def main():
    from detector import load_model, predict

    keep_awake()
    keys, files = [], {k: [] for k in KINDS}
    for method in CLASSES:
        for p in sorted((ROOT / "data_crops" / "sim" / method).glob("*/*_clean.png")):
            keys.append((method, p.parent.name, p.name[:5]))
            for kind in KINDS:
                files[kind].append(str(p)[: -len("clean.png")] + f"{kind}.png")
    probs = {}
    for name in MODELS:
        model = load_model(name)
        for kind in KINDS:
            probs[name, kind] = np.array(predict(model, files[kind]))
        print("skorlandi:", name, flush=True)

    with open(ROOT / "results" / "benzetim_kare.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sinif", "video", "kare", *(f"{m}_{k}" for m in MODELS for k in KINDS)])
        for i, key in enumerate(keys):
            w.writerow([*key, *(round(float(probs[m, k][i]), 5) for m in MODELS for k in KINDS)])

    thr = thresholds()
    y = np.array([method != "real" for method, _, _ in keys])
    # ayni kisi cifti (a_b, b_a, a, b) tek grup
    pairs = json.loads((ROOT / "models" / "ffpp_test.json").read_text())
    pair_of = {v: a for a, b in pairs for v in (a, b)}
    group = np.array([pair_of[video.split("_")[0]] for _, video, _ in keys])
    groups = [np.flatnonzero(group == g) for g in np.unique(group)]
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))]) for _ in range(N_BOOT)]

    rows = []
    for name in MODELS:
        clean_boot = np.array([roc_auc_score(y[i], probs[name, "clean"][i]) for i in draws])
        clean_auc = roc_auc_score(y, probs[name, "clean"])
        for kind in KINDS:
            p = probs[name, kind]
            boot = np.array([roc_auc_score(y[i], p[i]) for i in draws])
            auc = roc_auc_score(y, p)
            fake = p > thr[name]
            rows.append([name, kind, len(y), round(auc, 4), *np.percentile(boot, [2.5, 97.5]).round(4),
                         round(auc - clean_auc, 4), *np.percentile(boot - clean_boot, [2.5, 97.5]).round(4),
                         round(float(fake[y].mean()), 4), round(float(fake[~y].mean()), 4)])
    for kind in KINDS:
        votes = np.array([probs[m, kind] > thr[m] for m in MODELS])
        all_fake, all_real = votes.all(0), ~votes.any(0)
        decided = all_fake | all_real
        rows.append(["oy_birligi", kind, len(y), "", "", "", "", "", "",
                     round(float(all_fake[y].mean()), 4), round(float(all_fake[~y].mean()), 4)])
        print(f"oy_birligi {kind}: karar_orani={decided.mean():.3f} "
              f"karar_dogrulugu={(all_fake == y)[decided].mean():.3f}")
    with open(ROOT / "results" / "benzetim_ozet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "surum", "kare", "auc", "alt", "ust", "fark_temize_gore", "fark_alt", "fark_ust",
                    "sahte_yakalama", "yanlis_alarm"])
        w.writerows(rows)
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
