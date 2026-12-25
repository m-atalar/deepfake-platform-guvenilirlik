"""Tek gorselin tam incelemesi: yuz, model skorlari, platform izi, dosya izleri, test karnesi.

Uygulama ve komut satiri bunu kullanir. Bilerek yalniz OpenCV + numpy + Pillow yukler: torch, dlib, scipy ve
scikit-learn'un imzasiz dosyalari Windows Akilli Uygulama Denetimi'ne takilabiliyor. Modeller
export_onnx.py ile cevrildi. Yuz hizalama OpenCV YuNet ile yapilir (deneyler dlib ile yapildi); bu yuzden
buradaki karneler evaluate_app.py ile ayni hizalama kullanilarak ayrica olculdu.

Kullanim:  python src/analyze.py gorsel.jpg [...]   (ya da gorseli KONTROL_ET.bat ustune surukle)
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import provenance
import sikistirma
from models_info import MODELS, ROOT, decide, load_thresholds

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
RES = 256
MAX_SIDE = 1920  # egitim/test kareleri bundan buyuk degildi
LABELS = {"xception": "Xception (hazır)", "xception_ft4_aug": "Xception (ek eğitimli)", "effnb4": "EfficientNet-B4"}
YUNET = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
# faces.face_matrix ile ayni hedef noktalar (112'lik sablon -> 256, kenar payi 1.3)
_DST = np.array([[30.2946, 51.6963], [65.5318, 51.5014], [48.0252, 71.7366], [33.5493, 92.3655],
                 [62.7299, 92.2041]], np.float64)
_DST[:, 0] += 8.0
_DST = (_DST * RES / 112 + RES * 0.15) / 1.3


class Models(dict):
    """ad -> OpenCV agi; ayrica yuz bulucu ve harita agirliklari."""

    def __init__(self):
        super().__init__({m: cv2.dnn.readNetFromONNX(str(ROOT / "models" / f"{m}.onnx")) for m in MODELS})
        self.cam = {m: np.load(ROOT / "models" / f"{m}_cam.npy") for m in MODELS}
        self.faces = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.6, 0.3, 5000)


def load_models():
    return Models()


def _similarity(src, dst):
    """Olcek + donme + oteleme (Umeyama); skimage SimilarityTransform ile ayni cozum."""
    ms, md = src.mean(0), dst.mean(0)
    u, s, vt = np.linalg.svd((dst - md).T @ (src - ms) / len(src))
    d = np.array([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    rot = u @ np.diag(d) @ vt
    scale = (s * d).sum() / (src - ms).var(0).sum()
    return np.hstack([scale * rot, (md - scale * rot @ ms)[:, None]])


def find_face(models, bgr):
    """-> (kirpik, kare icindeki 4 kose, yuz genisligi px, bulunan yuz sayisi) ya da None. En buyuk yuz secilir."""
    models.faces.setInputSize((bgr.shape[1], bgr.shape[0]))
    _, faces = models.faces.detect(bgr)
    if faces is None or not len(faces):
        return None
    best = max(faces, key=lambda f: f[2] * f[3])
    m = _similarity(best[4:14].reshape(5, 2).astype(np.float64), _DST)
    inverse = cv2.invertAffineTransform(m)
    corners = np.array([[0, 0, 1], [RES, 0, 1], [RES, RES, 1], [0, RES, 1]]) @ inverse.T
    return cv2.warpAffine(bgr, m, (RES, RES)), corners, float(best[2]), len(faces)


def score(models, name, crop):
    """-> (sahte skoru, bolge haritasi 256x256 >= 0)."""
    net = models[name]
    net.setInput(cv2.dnn.blobFromImage(crop, 1 / 127.5, (RES, RES), (127.5,) * 3, swapRB=True))
    logits, feat = net.forward(["logits", "feat"])
    e = np.exp(logits[0] - logits[0].max())
    heat = np.maximum(np.tensordot(models.cam[name], feat[0], axes=1), 0).astype(np.float32)
    return float(e[1] / e.sum()), cv2.resize(heat, (RES, RES), interpolation=cv2.INTER_LINEAR)


def overlay(crop, heat):
    """Yuz kirpigi + harita -> BGR renkli gosterim. Harita kendi en buyugune gore olceklenir."""
    h = heat / heat.max() if heat.max() > 0 else heat
    color = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (0.6 * h)[..., None]
    return (crop * (1 - alpha) + color * alpha).astype(np.uint8)


def ela(bgr, quality=90):
    """Hata duzeyi analizi: %90 kalitede yeniden sikistirma farki, en buyuk fark 255 olacak sekilde."""
    _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    diff = cv2.absdiff(bgr, cv2.imdecode(buf, cv2.IMREAD_COLOR))
    return (diff.astype(np.float32) * 255 / max(1, int(diff.max()))).astype(np.uint8)


def analyze_bytes(data, name, models, thr):
    """Dosya baytlari -> sonuc sozlugu. Ozet (SHA-256) ile incelenen pikseller ayni baytlardan gelir."""
    out = {"ad": name, "sha256": hashlib.sha256(data).hexdigest(), "boyut": len(data)}
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        out["sikistirma"] = sikistirma.inspect(data, name)
    except (cv2.error, OSError, ValueError):
        image = None
    if image is None:
        return {**out, "hata": "okunamadi"}
    out["kaynak"] = provenance.inspect(data)
    scale = min(1.0, MAX_SIDE / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    out["gorsel"] = image
    face = find_face(models, image)
    if face is None:
        return {**out, "hata": "yuz_yok"}
    crop, corners, width, count = face
    probs, maps = {}, []
    for m in MODELS:
        probs[m], heat = score(models, m, crop)
        # harita yalnizca "sahte" diyen modellerden; her biri kendi en buyugune gore olceklenir
        if probs[m] > thr[m] and heat.max() > 0:
            maps.append(heat / heat.max())
    return {**out, "yuz": crop, "kose": corners, "yuz_px": width / scale, "yuz_sayisi": count, "skorlar": probs,
            "karar": decide(probs, thr), "harita": np.mean(maps, axis=0) if maps else None,
            "platform": out["sikistirma"]["ad"] if out["sikistirma"]["guc"] == "guclu" else None}


def analyze(path, models, thr):
    try:
        data = Path(path).read_bytes()
    except OSError:
        return {"hata": "okunamadi"}
    return analyze_bytes(data, Path(path).name, models, thr)


def main(paths):
    thr, models = load_thresholds(), load_models()
    verdicts = {"sahte": "YUZ DEGISTIRME IZI VAR (uc model de ayni fikirde).",
                "gercek": "Yuz degistirme izi BULUNAMADI. Bu, gorselin gercek oldugunu kanitlamaz.",
                "emin degilim": "EMIN DEGILIM: modeller anlasamadi, bu sonuca guvenme."}
    card = json.loads((ROOT / "results" / "uygulama_karnesi.json").read_text(encoding="utf-8"))["karne"]
    for path in paths:
        print(f"\n=== {Path(path).name}")
        r = analyze(path, models, thr)
        if r.get("kaynak", {}).get("yz"):
            print("DOSYA BEYANI:", provenance.describe(r["kaynak"]))
        if "hata" in r:
            print("Gorsel okunamadi (jpg, png ya da webp olmali)." if r["hata"] == "okunamadi"
                  else "Yuz bulunamadi: degerlendirme yapilamaz.")
            continue
        for m, p in r["skorlar"].items():
            print(f"  {LABELS[m]:24s} skor={p:.3f} esik={thr[m]:.3f} -> {'sahte' if p > thr[m] else 'gercek'}")
        print("SONUC:", verdicts[r["karar"]])
        kind = r["sikistirma"]["platform"] if r["platform"] else "original"
        c = card[kind]
        print(f"Platform izi: {r['platform'] or 'yok'}. Testte ({kind}, 150 gercek + 150 sahte) ayni karar "
              f"{c['gercek'][r['karar']]} gercek ve {c['sahte'][r['karar']]} sahte gorselde cikti.")
        print("Uyari: yalniz yuz degistirme/oynatma aranir. Tek basina kanit olarak kullanilmaz.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Kullanim: python src/analyze.py gorsel.jpg")
    main(sys.argv[1:])
