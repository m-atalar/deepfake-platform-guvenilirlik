"""Tek gorsel icin deepfake kontrolu ve guvenilirlik uyarisi.

Kullanim:  python src/analyze.py gorsel.jpg [...]   (ya da gorseli KONTROL_ET.bat ustune surukle)
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from detector import load_model, predict
from faces import crop_face
from match_platform import read
from reliability import MODELS, decide, thresholds

MAX_SIDE = 1920  # egitim/test kareleri bundan buyuk degildi
LABELS = {"xception": "Xception (hazir)", "xception_ft4_aug": "Xception (ek egitimli)", "effnb4": "EfficientNet-B4"}
VERDICTS = {
    "sahte": "SAHTE olma ihtimali yuksek (uc model de ayni fikirde).",
    "gercek": "Sahte izi BULUNAMADI. Bu, gorselin gercek oldugunu kanitlamaz.",
    "emin degilim": "EMIN DEGILIM: modeller anlasamadi, bu sonuca guvenme.",
}


def platform_hint(path):
    """JPEG tablolari WhatsApp/Telegram ciktisiyla ayni mi? Yalnizca bilgi amaclidir."""
    from degrade import _platform

    try:
        tables = Image.open(path).quantization
    except (AttributeError, OSError):
        return None
    for name, label in (("wa", "WhatsApp"), ("tg", "Telegram")):
        ref = _platform(name)[1]["qtables"]
        if {k: list(v) for k, v in tables.items()} == {k: list(v) for k, v in ref.items()}:
            return label
    return None


def load_models():
    return {m: load_model(m) for m in MODELS}


def analyze(path, models, thr):
    """Tek gorsel -> {"hata": ...} ya da {"gorsel", "yuz", "skorlar", "karar", "platform"}."""
    path = Path(path)
    try:
        image = read(path) if path.is_file() else None
    except (OSError, cv2.error):
        image = None
    if image is None:
        return {"hata": "okunamadi"}
    scale = min(1.0, MAX_SIDE / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    face = crop_face(image)
    if face is None:
        return {"hata": "yuz_yok", "gorsel": image}
    with tempfile.TemporaryDirectory() as tmp:
        crop = Path(tmp) / "face.png"
        cv2.imencode(".png", face)[1].tofile(crop)
        probs = {m: predict(model, [str(crop)])[0] for m, model in models.items()}
    return {"gorsel": image, "yuz": face, "skorlar": probs, "karar": decide(probs, thr),
            "platform": platform_hint(path)}


def main(paths):
    thr = thresholds()
    models = load_models()
    for path in map(Path, paths):
        print(f"\n=== {path.name}")
        r = analyze(path, models, thr)
        if "hata" in r:
            print("Gorsel okunamadi (jpg, png ya da webp olmali)." if r["hata"] == "okunamadi"
                  else "Yuz bulunamadi: degerlendirme yapilamaz.")
            continue
        for m, p in r["skorlar"].items():
            print(f"  {LABELS[m]:24s} skor={p:.3f} esik={thr[m]:.3f} -> {'sahte' if p > thr[m] else 'gercek'}")
        print("SONUC:", VERDICTS[r["karar"]])
        if r["platform"]:
            print(f"Not: dosya {r['platform']} sikistirmasi tasiyor.")
        print("Uyari: modeller FaceForensics++ ile egitildi. Baska yontemle uretilmis sahtelerin")
        print("yaklasik %40'i testte fark edilmedi. Tek basina kanit olarak kullanilmaz.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Kullanim: python src/analyze.py gorsel.jpg")
    main(sys.argv[1:])
