"""Bolge haritasi gercekten degistirilen yeri gosteriyor mu? FF++ maskeleriyle olcum.

Olculer (her sahte karede, maske = degistirilen pikseller):
  isabet    haritanin en yuksek noktasi maskenin icinde mi (rastgele sansi = maskenin alan orani)
  enerji    haritanin toplaminin maske icinde kalan payi (rastgele = alan orani)
  piksel_auc  harita degeri maske pikselini maske disindan ayirabiliyor mu (rastgele = 0,5)
Karsilastirma tabani "merkez": modele hic bakmayan, yuzun ortasina sabit bir leke. Yuzler hizali
oldugu icin harita bunu gecemiyorsa bilgi tasimiyor demektir.
Kararlilik: ayni karenin temiz ve sikistirilmis haritalari arasindaki korelasyon.

Kullanim:  python src/evaluate_heatmap.py   (once prepare_sim.py)
Cikti:  results/harita_ozet.csv, results/harita_kararlilik.csv
        ve demo/harita/ ornekleri (veri seti karesi icerdigi icin depoya girmez)
"""
import csv

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from awake import keep_awake
from faces import RES, ROOT
from heatmap import cam, overlay
from prepare_sim import CLASSES
from reliability import MODELS, thresholds

BATCH = 32
KINDS = ("clean", "wa", "tg")


def read(path, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, np.uint8), flag)


def center_map():
    yy, xx = np.mgrid[:RES, :RES] - (RES - 1) / 2
    return np.exp(-(xx ** 2 + yy ** 2) / (2 * (RES / 5) ** 2)).astype(np.float32)


def measure(heat, mask):
    """-> (isabet, enerji, piksel_auc, alan_orani)."""
    area = mask.mean()
    hit = bool(mask[np.unravel_index(np.argmax(heat), heat.shape)])
    total = heat.sum()
    energy = float(heat[mask].sum() / total) if total > 0 else float(area)
    step = slice(None, None, 4)  # piksel AUC icin her 4. piksel yeterli
    m, h = mask[step, step].ravel(), heat[step, step].ravel()
    auc = roc_auc_score(m, h) if 0 < m.sum() < m.size else np.nan
    return hit, energy, auc, area


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def main():
    from detector import load_model

    keep_awake()
    thr = thresholds()
    center = center_map()
    models = {m: load_model(m) for m in MODELS}
    summary, stability = [], []
    examples = ROOT / "demo" / "harita"
    examples.mkdir(parents=True, exist_ok=True)
    for method in [c for c in CLASSES if c != "real"]:
        stems = [str(p)[: -len("mask.png")]
                 for p in sorted((ROOT / "data_crops" / "sim" / method).glob("*/*_mask.png"))]
        # tamamen bos ya da tum kirpigi kaplayan maskede konum olculemez
        masks = [read(s + "mask.png", cv2.IMREAD_GRAYSCALE) > 0 for s in stems]
        keep = [i for i, m in enumerate(masks) if 0.01 < m.mean() < 0.99]
        stems, masks = [stems[i] for i in keep], [masks[i] for i in keep]
        base = np.array([measure(center, m) for m in masks], float)
        for name, model in models.items():
            values = {k: [] for k in KINDS}
            corr = {k: [] for k in ("wa", "tg")}
            detected = {k: [] for k in KINDS}
            shown = 0
            for start in range(0, len(stems), BATCH):
                batch = stems[start:start + BATCH]
                maps = {}
                for kind in KINDS:
                    crops = [read(f"{s}{kind}.png") for s in batch]
                    probs, maps[kind] = cam(model, crops)
                    detected[kind] += [p > thr[name] for p in probs]
                    values[kind] += [measure(h, masks[start + j]) for j, h in enumerate(maps[kind])]
                    if kind == "clean" and name == "xception_ft4_aug":
                        for j, s in enumerate(batch):
                            # her videodan ilk yakalanan kare; yonteme gore ilk 3 video
                            if shown < 3 * 8 and shown % 8 == 0 and probs[j] > thr[name]:
                                mask3 = cv2.cvtColor(masks[start + j].astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
                                row = np.hstack([crops[j], overlay(crops[j], maps[kind][j]), mask3])
                                cv2.imencode(".png", row)[1].tofile(examples / f"{method}_{shown // 8 + 1}.png")
                            shown += probs[j] > thr[name]
                for kind in ("wa", "tg"):
                    corr[kind] += [correlation(maps["clean"][j], maps[kind][j]) for j in range(len(batch))]
            for kind in KINDS:
                v = np.array(values[kind], float)
                d = np.array(detected[kind])  # harita yalnizca model "sahte" dediginde anlamli
                for label, vals in ((name, v[d]), ("merkez", base[d])):
                    summary.append([method, name, kind, label, int(d.sum()), len(d),
                                    round(float(vals[:, 0].mean()), 4), round(float(vals[:, 1].mean()), 4),
                                    round(float(np.nanmean(vals[:, 2])), 4), round(float(vals[:, 3].mean()), 4)])
            for kind in ("wa", "tg"):
                both = np.array(detected["clean"]) & np.array(detected[kind])
                c = np.array(corr[kind])[both]
                stability.append([method, name, kind, int(both.sum()), round(float(np.nanmedian(c)), 4),
                                  round(float(np.nanmean(c)), 4)])
            print(method, name, "bitti", flush=True)

    with open(ROOT / "results" / "harita_ozet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["yontem", "model", "surum", "harita", "yakalanan_kare", "toplam_kare", "isabet", "enerji",
                    "piksel_auc", "maske_alan_orani"])
        w.writerows(summary)

    # gercek platform ciktilari: testset sahteleri, orijinal ile WA/TG haritasi ne kadar ayni
    meta = list(csv.DictReader(open(ROOT / "testset" / "manifest.csv", encoding="utf-8")))
    fakes = [r["id"] for r in meta if r["label"] == "1"]
    crops_dir = ROOT / "data_crops" / "testset"
    for name, model in models.items():
        out = {}
        for ver in ("original", "whatsapp", "telegram"):
            probs, maps = [], []
            for start in range(0, len(fakes), BATCH):
                p, m = cam(model, [read(crops_dir / ver / f"{i}.png") for i in fakes[start:start + BATCH]])
                probs += p
                maps += list(m)
            out[ver] = (np.array(probs) > thr[name], maps)
        for ver in ("whatsapp", "telegram"):
            both = np.flatnonzero(out["original"][0] & out[ver][0])
            c = [correlation(out["original"][1][i], out[ver][1][i]) for i in both]
            stability.append(["testset_gercek_platform", name, ver, len(c), round(float(np.nanmedian(c)), 4),
                              round(float(np.nanmean(c)), 4)])
    with open(ROOT / "results" / "harita_kararlilik.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["veri", "model", "surum", "kare", "korelasyon_ortanca", "korelasyon_ort"])
        w.writerows(stability)
    for r in summary:
        if r[2] == "clean":
            print(*r)
    for r in stability:
        print(*r)


if __name__ == "__main__":
    main()
