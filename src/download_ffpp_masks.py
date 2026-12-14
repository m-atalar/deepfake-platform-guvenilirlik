"""FF++ resmi test bolumunun maske videolari (hangi piksellerin degistirildigi).

Kullanim:  python src/download_ffpp_masks.py
Cikti:  data_ffpp_masks/<yontem>/<video>.mp4
"""
import json
import os
import socket
import urllib.request

from awake import keep_awake
from download_ffpp_test import BASE, ROOT

METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def main():
    keep_awake()
    socket.setdefaulttimeout(60)
    pairs = json.loads((ROOT / "models" / "ffpp_test.json").read_text())
    names = [n for a, b in pairs for n in (f"{a}_{b}", f"{b}_{a}")]
    failed = []
    for method in METHODS:
        out = ROOT / "data_ffpp_masks" / method
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            assert name.replace("_", "").isdigit(), name
            dst = out / f"{name}.mp4"
            if dst.exists():
                continue
            tmp = dst.with_suffix(".part")
            url = f"{BASE}manipulated_sequences/{method}/masks/videos/{name}.mp4"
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


if __name__ == "__main__":
    main()
