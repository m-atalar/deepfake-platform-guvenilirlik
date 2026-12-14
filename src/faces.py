"""Yuz bulma, hizalama ve kirpma.

DeepfakeBench preprocessing/preprocess.py ile ayni yontem (dlib 81 nokta, 5 anahtar nokta,
olcek 1.3, 256x256). Hazir agirliklar bu kirpmayla egitildigi icin degistirilmemeli.
"""
from pathlib import Path

import cv2
import dlib
import numpy as np
from skimage import transform as trans

ROOT = Path(__file__).resolve().parent.parent
RES = 256
_detector = None
_predictor = None


def _init():
    global _detector, _predictor
    if _detector is None:
        _detector = dlib.get_frontal_face_detector()
        _predictor = dlib.shape_predictor(str(ROOT / "models" / "shape_predictor_81_face_landmarks.dat"))


def crop_face(bgr, scale=1.3):
    """BGR kare -> BGR 256x256 yuz kirpigi; yuz bulunamazsa None."""
    m = face_matrix(bgr, scale)
    return None if m is None else cv2.warpAffine(bgr, m, (RES, RES))


def face_matrix(bgr, scale=1.3):
    """Kareyi 256x256 hizali yuz kirpigina goturen 2x3 donusum; yuz bulunamazsa None."""
    _init()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    faces = _detector(rgb, 1)
    if not len(faces):
        return None
    face = max(faces, key=lambda r: r.width() * r.height())
    shape = _predictor(rgb, face)
    pts = np.array([[shape.part(i).x, shape.part(i).y] for i in (37, 44, 30, 49, 55)], np.float32)

    dst = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366],
                    [33.5493, 92.3655], [62.7299, 92.2041]], np.float32)
    dst[:, 0] += 8.0
    dst *= RES / 112
    margin = RES * (scale - 1) / 2
    dst += margin
    dst *= RES / (RES + 2 * margin)

    tform = trans.SimilarityTransform()
    tform.estimate(pts, dst)
    return tform.params[0:2, :]


def frame_indices(path, num):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return np.linspace(0, max(total - 1, 0), num, endpoint=True, dtype=int)


def read_frames(path, num):
    """Videodan esit aralikli num kare: (indeks, BGR kare) uretir."""
    wanted = set(int(i) for i in frame_indices(path, num))
    cap = cv2.VideoCapture(str(path))
    idx = 0
    while wanted:
        if not cap.grab():
            break
        if idx in wanted:
            ok, frame = cap.retrieve()
            wanted.discard(idx)
            if ok:
                yield idx, frame
        idx += 1
    cap.release()
