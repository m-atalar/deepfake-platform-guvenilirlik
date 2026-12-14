"""Platformdan indirilen gorselleri (adlari degismis) orijinalleriyle eslestirir.

Kullanim:  python src/match_platform.py whatsapp     (ya da telegram)
Girdi:  testset/<platform>_indirilen/ icindeki tum gorseller
Cikti:  testset/<platform>/imgNNN.<uzanti> ve eslesme raporu
"""
import shutil
import sys

import cv2
import numpy as np

from faces import ROOT

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def read(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def thumb(img):
    t = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    return t.astype(np.float32)


def main(platform):
    ts = ROOT / "testset"
    originals = {p.stem: p for p in sorted((ts / "original").glob("*.png"))}
    names = list(originals)
    thumbs = np.stack([thumb(read(originals[n])) for n in names])
    out = ts / platform
    out.mkdir(exist_ok=True)

    best = {}  # id -> (hata, dosya)
    bad = []
    files = sorted(p for p in (ts / f"{platform}_indirilen").iterdir() if p.suffix.lower() in EXTS)
    for f in files:
        img = read(f)
        near = np.argsort(np.abs(thumbs - thumb(img)).mean(axis=(1, 2)))[:8]
        scores = []
        for i in near:
            orig = read(originals[names[i]])
            # en-boy orani uymayan aday ayni gorsel olamaz
            if abs(orig.shape[1] / orig.shape[0] - img.shape[1] / img.shape[0]) > 0.02:
                continue
            # tam cozunurlukte fark: ayni videonun gercek/sahte kareleri yalnizca yuzde ayrisir
            re = cv2.resize(img, (orig.shape[1], orig.shape[0]))
            diff = cv2.GaussianBlur(cv2.absdiff(orig, re).astype(np.float32).mean(axis=2), (0, 0), 6)
            scores.append((float(np.percentile(diff, 99.5)), names[i]))
        scores.sort()
        # mutlak hata makul olmali ve ikinci en iyi adaydan belirgin ayrilmali
        if not scores or scores[0][0] > 45 or (len(scores) > 1 and scores[0][0] > 0.8 * scores[1][0]):
            bad.append(f.name)
            continue
        err, name = scores[0]
        if name not in best or err < best[name][0]:
            best[name] = (err, f)

    for old in out.iterdir():
        old.unlink()
    for name, (_, f) in best.items():
        shutil.copy(f, out / (name + f.suffix.lower()))
    missing = [n for n in names if n not in best]
    print(f"{platform}: {len(files)} dosya, {len(best)}/{len(names)} eslesti")
    print("eslesmeyen dosyalar:", bad)
    print("eksik orijinaller:", missing)


if __name__ == "__main__":
    main(sys.argv[1])
