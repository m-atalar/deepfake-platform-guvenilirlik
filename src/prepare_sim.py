"""FF++ test videolarindan temiz / WhatsApp benzeri / Telegram benzeri yuz kirpiklari ve maskeler.

Video basina 8 kare (diger olcumlerle ayni indeksler). Bozulma tam kareye uygulanir, yuz temiz
karede bulunan donusumle kirpilir (egitim hattiyla ayni).
Kullanim:  python src/prepare_sim.py
Cikti:  data_crops/sim/<sinif>/<video>/<kare>_{clean,wa,tg}.png ve sahteler icin <kare>_mask.png
"""
from multiprocessing import Pool

import cv2
import numpy as np

from awake import keep_awake
from degrade import degrade
from faces import RES, ROOT, face_matrix, read_frames

NUM = 8
# sinif -> video klasoru (data_ffpp_test altinda)
CLASSES = {"real": "real", "Deepfakes": "fake", "Face2Face": "Face2Face", "FaceSwap": "FaceSwap",
           "NeuralTextures": "NeuralTextures"}


def save(path, image):
    cv2.imencode(".png", image)[1].tofile(path)


def one_video(job):
    method, video, out = job
    out.mkdir(parents=True, exist_ok=True)
    done = out / "done"
    if done.exists():
        return
    matrices = {}
    for idx, frame in read_frames(video, NUM):
        matrix = face_matrix(frame)
        if matrix is None:
            continue
        matrices[idx] = matrix
        for kind in ("clean", "wa", "tg"):
            image, scale = (frame, 1.0) if kind == "clean" else degrade(frame, kind)
            m = matrix.copy()
            m[:, :2] /= scale
            save(out / f"{idx:05d}_{kind}.png", cv2.warpAffine(image, m, (RES, RES)))
    if method != "real":
        mask_video = ROOT / "data_ffpp_masks" / method / video.name
        for idx, frame in read_frames(mask_video, NUM):
            # indeksler ayni olsun diye maske videosunun kare sayisi sahte videoyla ayni olmali
            if idx in matrices:
                binary = ((frame.max(axis=2) > 127) * 255).astype(np.uint8)
                save(out / f"{idx:05d}_mask.png", cv2.warpAffine(binary, matrices[idx], (RES, RES),
                                                                 flags=cv2.INTER_NEAREST))
    done.touch()


def main():
    keep_awake()
    jobs = [(method, v, ROOT / "data_crops" / "sim" / method / v.stem)
            for method, folder in CLASSES.items() for v in sorted((ROOT / "data_ffpp_test" / folder).glob("*.mp4"))]
    print("video:", len(jobs), flush=True)
    with Pool(8) as pool:
        for n, _ in enumerate(pool.imap_unordered(one_video, jobs), 1):
            if n % 100 == 0:
                print(n, "/", len(jobs), flush=True)
    for method in CLASSES:
        d = ROOT / "data_crops" / "sim" / method
        print(method, "kare:", len(list(d.rglob("*_clean.png"))), "maske:", len(list(d.rglob("*_mask.png"))))


if __name__ == "__main__":
    main()
