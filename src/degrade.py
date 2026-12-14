"""Paylasim platformu benzeri bozulma (kucultme + JPEG).

WhatsApp / Telegram ayarlari pilot/ klasorundeki gercek ciktilardan okunur
(niceleme tablolari, renk ornekleme, uzun kenar siniri). testset kullanilmaz.

Kontrol:  python src/degrade.py   (simulasyon ile gercek platform ciktisi arasindaki fark)
"""
import io

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

from faces import ROOT

PLATFORMS = {"wa": ("pilot/whatsapp/img1.jpeg", 1600), "tg": ("pilot/telegram/img1.jpg", 1280)}
_settings = {}


def _platform(name):
    if name not in _settings:
        path, max_side = PLATFORMS[name]
        im = Image.open(ROOT / path)
        _settings[name] = (max_side, dict(qtables=im.quantization, subsampling=JpegImagePlugin.get_sampling(im)))
    return _settings[name]


def _jpeg(bgr, **save):
    buf = io.BytesIO()
    Image.fromarray(bgr[:, :, ::-1]).save(buf, "JPEG", **save)
    return np.ascontiguousarray(np.asarray(Image.open(buf).convert("RGB"))[:, :, ::-1])


def _shrink(bgr, factor):
    if factor >= 1:
        return bgr
    size = (round(bgr.shape[1] * factor), round(bgr.shape[0] * factor))
    return cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)


def degrade(bgr, kind, rng=None):
    """kind: "wa", "tg" ya da "rnd" (rastgele kucultme + kalite). -> (bozulmus kare, olcek)."""
    if kind == "rnd":
        small = _shrink(bgr, rng.uniform(0.5, 1.0))
        out = _jpeg(small, quality=int(rng.integers(40, 96)))
    else:
        max_side, save = _platform(kind)
        small = _shrink(bgr, max_side / max(bgr.shape[:2]))
        out = _jpeg(small, **save)
    return out, small.shape[1] / bgr.shape[1]


def check():
    for kind, folder in (("wa", "whatsapp"), ("tg", "telegram")):
        sim, none = [], []
        for real_path in sorted((ROOT / "testset" / folder).iterdir()):
            orig = cv2.imread(str(ROOT / "testset" / "original" / f"{real_path.stem}.png"))
            real = cv2.imread(str(real_path))
            out, _ = degrade(orig, kind)
            if out.shape != real.shape:
                continue
            sim.append(np.abs(out.astype(np.int16) - real).mean())
            none.append(np.abs(cv2.resize(orig, real.shape[1::-1]).astype(np.int16) - real).mean())
        print(f"{folder}: n={len(sim)} gercek cikti ile ort. piksel farki: simulasyon {np.mean(sim):.2f}, "
              f"hic bozmadan {np.mean(none):.2f}")


if __name__ == "__main__":
    check()
