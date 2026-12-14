"""2. asama: platformlardan gecirilecek 300 tam kare (150 gercek + 150 sahte).

FF++ test: 50 cift -> 100 gercek + 100 Deepfakes (video basina 1 kare).
Celeb-DF v2 test: 50 gercek + 50 sahte (video basina 1 kare).
Cikti: testset/original/imgNNN.png (kayipsiz), testset/manifest.csv,
       testset/gonderilecek/parti_XX/ (30'arli kopyalar, gondermek icin)
"""
import csv
import json
import random
import shutil

import cv2
import numpy as np

from faces import ROOT, crop_face, read_frames
from validate_detector import jobs_celebdf

SEED = 42


def first_face_frame(video, rng):
    """Videonun 8 esit aralikli karesinden, yuz bulunan rastgele biri."""
    frames = list(read_frames(video, 8))
    rng.shuffle(frames)
    for idx, frame in frames:
        if crop_face(frame) is not None:
            return idx, frame
    return None


def main():
    rng = random.Random(SEED)
    out = ROOT / "testset"
    (out / "original").mkdir(parents=True, exist_ok=True)

    pairs = json.loads((ROOT / "models" / "ffpp_test.json").read_text())
    rng.shuffle(pairs)
    ff = ROOT / "data_ffpp_test"
    groups = [
        ("ffpp", 0, 100, [ff / "real" / f"{i}.mp4" for p in pairs for i in p]),
        ("ffpp", 1, 100, [ff / "fake" / f"{n}.mp4" for a, b in pairs for n in (f"{a}_{b}", f"{b}_{a}")]),
    ]
    celeb = list(jobs_celebdf())
    rng.shuffle(celeb)
    for label in (0, 1):
        groups.append(("celebdf", label, 50, [v for v, y, _ in celeb if y == label]))

    picked = []
    for source, label, need, videos in groups:
        got = 0
        for v in videos:
            if got == need:
                break
            hit = first_face_frame(v, rng)
            if hit:
                picked.append((source, label, v, *hit))
                got += 1
        print(source, label, got, "/", need, flush=True)

    rng.shuffle(picked)  # etiket dosya adindan/sirasindan anlasilmasin
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "label", "source", "video", "frame"])
        for n, (source, label, v, idx, frame) in enumerate(picked, 1):
            name = f"img{n:03d}"
            cv2.imencode(".png", frame)[1].tofile(out / "original" / f"{name}.png")
            w.writerow([name, label, source, v.relative_to(ROOT).as_posix(), idx])
            batch = out / "gonderilecek" / f"parti_{(n - 1) // 30 + 1:02d}"
            batch.mkdir(parents=True, exist_ok=True)
            shutil.copy(out / "original" / f"{name}.png", batch / f"{name}.png")
    for d in ("whatsapp_indirilen", "telegram_indirilen"):
        (out / d).mkdir(exist_ok=True)
    print("toplam", len(picked))


if __name__ == "__main__":
    main()
