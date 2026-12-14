"""H3: egitim/dogrulama videolarindan yuz kirpiklari (video basina 8 kare).

Bozulma tam kareye uygulanir, yuz sonra kirpilir (test hattiyla ayni sira).
Cikti: data_crops/{train,val}/{real,fake,Face2Face,FaceSwap,NeuralTextures}/<video>/<kare>_<tur>.png
Turler: clean, wa, tg (egitimde ayrica rnd). Yarida kalirsa tekrar calistirilabilir.
"""
import zlib
from multiprocessing import Pool

import cv2
import numpy as np

from awake import keep_awake
from degrade import degrade
from faces import RES, ROOT, face_matrix, read_frames

NUM = 8
KINDS = {"train": ("clean", "wa", "tg", "rnd"), "val": ("clean", "wa", "tg")}
LABELS = ("real", "fake", "Face2Face", "FaceSwap", "NeuralTextures")  # fake = Deepfakes


def one_video(job):
    split, video, out = job
    out.mkdir(parents=True, exist_ok=True)
    done = out / "done"
    if done.exists():
        return 0
    rng = np.random.default_rng(zlib.crc32(f"{split}/{out.parent.name}/{out.name}".encode()))
    count = 0
    for idx, frame in read_frames(video, NUM):
        matrix = face_matrix(frame)
        if matrix is None:
            continue
        for kind in KINDS[split]:
            image, scale = (frame, 1.0) if kind == "clean" else degrade(frame, kind, rng)
            m = matrix.copy()
            m[:, :2] /= scale
            face = cv2.warpAffine(image, m, (RES, RES))
            cv2.imencode(".png", face)[1].tofile(out / f"{idx:05d}_{kind}.png")
        count += 1
    done.touch()
    return count


def main():
    keep_awake()
    jobs = [(split, v, ROOT / "data_crops" / split / label / v.stem)
            for split in KINDS for label in LABELS
            for v in sorted((ROOT / "data_ffpp_train" / split / label).glob("*.mp4"))]
    print("video:", len(jobs), flush=True)
    with Pool(8) as pool:
        for n, _ in enumerate(pool.imap_unordered(one_video, jobs), 1):
            if n % 200 == 0:
                print(n, "/", len(jobs), flush=True)
    for split in KINDS:
        print(split, "kare:", len(list((ROOT / "data_crops" / split).rglob("*_clean.png"))))


if __name__ == "__main__":
    main()
