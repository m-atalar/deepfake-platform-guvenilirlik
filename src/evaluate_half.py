"""Yarim yuz testi: harita degistirilen tarafi gosterebiliyor mu?

FF++ maskeleri yuzun tamamina yakinini kapladigi icin "maske icinde mi" olcusu ayirt edici degil
(yuzun ortasina sabit bir leke de basarili cikiyor). Burada gercek karenin YALNIZ BIR YARISINA
(sol / sag / ust / alt, rastgele) sahte pikseller yapistirilir ve haritanin agirliginin o yariya kayip
kaymadigina bakilir. Sahte video a_b ile gercek video a ayni karelere sahiptir.
Yazi tura sansi ve modele bakmayan her sabit harita 0,5 alir (yarilar rastgele secildigi icin).

Kullanim:  python src/evaluate_half.py
Cikti:  results/harita_yarim.csv, data_crops/half/ (kirpiklar), demo/harita/yarim_*.png
"""
import csv
import zlib
from multiprocessing import Pool

import cv2
import numpy as np

from awake import keep_awake
from faces import RES, ROOT, face_matrix, read_frames
from heatmap import cam, overlay
from prepare_sim import CLASSES
from reliability import MODELS, thresholds

NUM = 4
BATCH = 32
SIDES = ("sol", "sag", "ust", "alt")
METHODS = [c for c in CLASSES if c != "real"]


def one_video(job):
    method, video, out = job
    out.mkdir(parents=True, exist_ok=True)
    done = out / "done"
    if done.exists():
        return
    real_video = ROOT / "data_ffpp_test" / "real" / f"{video.stem.split('_')[0]}.mp4"
    fakes = dict(read_frames(video, NUM))
    masks = dict(read_frames(ROOT / "data_ffpp_masks" / method / video.name, NUM))
    cap = cv2.VideoCapture(str(real_video))
    wanted, reals, i = set(fakes), {}, 0
    while wanted and cap.grab():
        if i in wanted:
            reals[i] = cap.retrieve()[1]
            wanted.discard(i)
        i += 1
    cap.release()
    rng = np.random.default_rng(zlib.crc32(f"{method}/{video.stem}".encode()))
    for idx, fake in fakes.items():
        side = SIDES[rng.integers(4)]
        real, mask = reals.get(idx), masks.get(idx)
        if real is None or mask is None or not real.shape == fake.shape == mask.shape:
            continue
        inside = mask.max(axis=2) > 127
        if inside.sum() < 400:
            continue
        # hizalama denetimi: maskeden uzakta sahte ve gercek kare ayni olmali
        outside = cv2.dilate(inside.astype(np.uint8), np.ones((31, 31), np.uint8)) == 0
        if np.abs(fake.astype(np.int16) - real)[outside].mean() > 8:
            continue
        matrix = face_matrix(fake)
        if matrix is None:
            continue
        ys, xs = np.nonzero(inside)
        yy, xx = np.mgrid[: fake.shape[0], : fake.shape[1]]
        half = {"sol": xx < np.median(xs), "sag": xx >= np.median(xs),
                "ust": yy < np.median(ys), "alt": yy >= np.median(ys)}[side]
        # yapistirma kenari yapay iz birakmasin diye yumusatilir
        alpha = cv2.GaussianBlur((inside & half).astype(np.float32), (0, 0), 3)[..., None]
        mixed = np.clip(real + alpha * (fake.astype(np.float32) - real), 0, 255).astype(np.uint8)
        warp = lambda im: cv2.warpAffine(im, matrix, (RES, RES))
        region = lambda b: warp((b * 255).astype(np.uint8)) > 127
        cv2.imencode(".png", warp(mixed))[1].tofile(out / f"{idx:05d}_{side}.png")
        cv2.imencode(".png", (region(inside & half) * 255).astype(np.uint8))[1].tofile(out / f"{idx:05d}_{side}_degisen.png")
        cv2.imencode(".png", (region(inside & ~half) * 255).astype(np.uint8))[1].tofile(out / f"{idx:05d}_{side}_ayni.png")
    done.touch()


def read(path, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(path, np.uint8), flag)


def main():
    from detector import load_model

    keep_awake()
    jobs = [(m, v, ROOT / "data_crops" / "half" / m / v.stem)
            for m in METHODS for v in sorted((ROOT / "data_ffpp_test" / CLASSES[m]).glob("*.mp4"))]
    with Pool(8) as pool:
        for n, _ in enumerate(pool.imap_unordered(one_video, jobs), 1):
            if n % 100 == 0:
                print("kirpma", n, "/", len(jobs), flush=True)

    thr = thresholds()
    examples = ROOT / "demo" / "harita"
    examples.mkdir(parents=True, exist_ok=True)
    models = {m: load_model(m) for m in MODELS}
    rows = []
    for method in METHODS:
        files = [p for s in SIDES for p in sorted((ROOT / "data_crops" / "half" / method).glob(f"*/*_{s}.png"))]
        for name, model in models.items():
            share, detected, video = [], [], []
            for start in range(0, len(files), BATCH):
                batch = files[start:start + BATCH]
                crops = [read(p) for p in batch]
                probs, maps = cam(model, crops)
                for p, crop, prob, heat in zip(batch, crops, probs, maps):
                    changed = read(p.with_name(f"{p.stem}_degisen.png"), cv2.IMREAD_GRAYSCALE) > 0
                    same = read(p.with_name(f"{p.stem}_ayni.png"), cv2.IMREAD_GRAYSCALE) > 0
                    if not changed.any() or not same.any():
                        continue
                    # iki yarinin ortalama harita degeri (alan farki sonucu etkilemesin)
                    a, b = float(heat[changed].mean()), float(heat[same].mean())
                    share.append(a / (a + b) if a + b > 0 else 0.5)
                    detected.append(prob > thr[name])
                    video.append(p.parent.name)
                    if name == "xception_ft4_aug" and prob > thr[name] and \
                            not (examples / f"yarim_{method}_{p.stem.split('_')[1]}.png").exists():
                        three = [crop, overlay(crop, heat), cv2.cvtColor((changed * 255).astype(np.uint8),
                                                                         cv2.COLOR_GRAY2BGR)]
                        cv2.imencode(".png", np.hstack(three))[1].tofile(
                            examples / f"yarim_{method}_{p.stem.split('_')[1]}.png")
            share, detected = np.array(share), np.array(detected)
            d = share[detected]
            # guven araligi: ayni videonun kareleri birlikte yeniden orneklenir
            v = np.array(video)[detected]
            groups = [np.flatnonzero(v == g) for g in np.unique(v)]
            rng = np.random.default_rng(42)
            boot = [(d[np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])] > 0.5).mean()
                    for _ in range(2000)]
            low, high = np.percentile(boot, [2.5, 97.5])
            rows.append([method, name, len(share), int(detected.sum()), round(float(detected.mean()), 4),
                         round(float((d > 0.5).mean()), 4) if len(d) else "",
                         round(float(d.mean()), 4) if len(d) else "", round(float(low), 4), round(float(high), 4)])
            print(*rows[-1], flush=True)
    with open(ROOT / "results" / "harita_yarim.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["yontem", "model", "kare", "sahte_denen", "yakalama", "dogru_taraf_orani", "degisen_taraf_payi", "dogru_taraf_alt", "dogru_taraf_ust"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
