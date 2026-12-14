"""Ek egitimli modeller diger FF++ yontemlerinde kotulesti mi?

FF++ resmi test bolumu, c23: Face2Face, FaceSwap, NeuralTextures (+ Deepfakes) sahteleri,
hepsi ayni gercek videolara karsi; video basina 8 kare.
Cikti: data_ffpp_test/<yontem>/, results/yontemler_kare.csv, results/yontemler_ozet.csv
"""
import csv
import json
import os
import socket
import urllib.request
from multiprocessing import Pool

import numpy as np
from sklearn.metrics import roc_auc_score

from awake import keep_awake
from download_ffpp_test import BASE, ROOT
from reliability import MODELS, thresholds
from validate_detector import crop_video

METHODS = ("Face2Face", "FaceSwap", "NeuralTextures")
ALL_MODELS = ("xception", "xception_ft_clean", "xception_ft_aug", "xception_ft4_clean", "xception_ft4_aug", "effnb4")


def download():
    socket.setdefaulttimeout(60)
    pairs = json.loads((ROOT / "models" / "ffpp_test.json").read_text())
    names = [n for a, b in pairs for n in (f"{a}_{b}", f"{b}_{a}")]
    failed = []
    for method in METHODS:
        out = ROOT / "data_ffpp_test" / method
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            assert name.replace("_", "").isdigit(), name
            dst = out / f"{name}.mp4"
            if dst.exists():
                continue
            tmp = dst.with_suffix(".part")
            url = f"{BASE}manipulated_sequences/{method}/c23/videos/{name}.mp4"
            for _ in range(3):
                try:
                    urllib.request.urlretrieve(url, tmp)
                    os.replace(tmp, dst)
                    break
                except OSError as e:
                    error = str(e)
            else:
                failed.append((method, name, error))
        files = list(out.glob("*.mp4"))
        print(method, len(files), "/", len(names), f"{sum(f.stat().st_size for f in files) / 1e9:.2f} GB", flush=True)
    print("basarisiz:", failed[:10], flush=True)


def main():
    from detector import load_model, predict

    keep_awake()
    download()
    sources = {"real": ("real", 0), "Deepfakes": ("fake", 1), **{m: (m, 1) for m in METHODS}}
    videos = {}
    with Pool(6) as pool:
        for method, (folder, label) in sources.items():
            jobs = [(v, label, ROOT / "data_crops" / "ffpp_test" / folder / v.stem)
                    for v in sorted((ROOT / "data_ffpp_test" / folder).glob("*.mp4"))]
            videos[method] = pool.map(crop_video, jobs, chunksize=1)
            print("kirpildi:", method, len(jobs), flush=True)

    files = [f for vids in videos.values() for _, _, fs in vids for f in fs]
    probs = {}
    for name in ALL_MODELS:
        probs[name] = dict(zip(files, predict(load_model(name), files)))
        print("skorlandi:", name, flush=True)

    with open(ROOT / "results" / "yontemler_kare.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["yontem", "video", "kare", "label", *ALL_MODELS])
        for method, vids in videos.items():
            for vid, label, fs in vids:
                for f in fs:
                    w.writerow([method, vid, os.path.basename(f), label, *(round(probs[m][f], 5) for m in ALL_MODELS)])

    thr = thresholds()
    real = [f for _, _, fs in videos["real"] for f in fs]
    rows = []
    for method in ("Deepfakes", *METHODS):
        fake = [f for _, _, fs in videos[method] for f in fs]
        y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
        for m in ALL_MODELS:
            p = np.array([probs[m][f] for f in real + fake])
            t = thr.get(m)
            rows.append([method, m, len(fake), round(roc_auc_score(y, p), 4),
                         round(float((p[y == 1] > 0.5).mean()), 4),
                         "" if t is None else round(float((p[y == 1] > t).mean()), 4),
                         "" if t is None else round(float((p[y == 0] > t).mean()), 4)])
        votes = np.array([[probs[m][f] > thr[m] for f in real + fake] for m in MODELS])
        all_fake, all_real = votes.all(0), ~votes.any(0)
        rows.append([method, "oy_birligi", len(fake), "", "", round(float(all_fake[y == 1].mean()), 4),
                     round(float(all_fake[y == 0].mean()), 4)])
        rows.append([method, "oy_birligi_sahteye_gercek", len(fake), "", "",
                     round(float(all_real[y == 1].mean()), 4), ""])
    with open(ROOT / "results" / "yontemler_ozet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["yontem", "model", "sahte_kare", "auc", "yakalama_0.5", "yakalama_esik", "yanlis_alarm_esik"])
        w.writerows(rows)
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
