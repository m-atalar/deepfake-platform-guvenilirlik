"""FF++ resmi test bolumundeki (splits/test.json) c23 videolarini indirir.

Kullanim sartlari kullanici tarafindan 06.12.2026'da kabul edildi.
Cikti: data_ffpp_test/{real,fake}/*.mp4  (gercek + Deepfakes)
"""
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://kaldir.vc.in.tum.de/faceforensics/v3/"
SETS = {
    "real": "original_sequences/youtube/c23/videos/",
    "fake": "manipulated_sequences/Deepfakes/c23/videos/",
}


def main():
    pairs = json.loads((ROOT / "models" / "ffpp_test.json").read_text())
    names = {
        "real": [i for p in pairs for i in p],
        "fake": [n for a, b in pairs for n in (f"{a}_{b}", f"{b}_{a}")],
    }
    failed = []
    for label, ids in names.items():
        out = ROOT / "data_ffpp_test" / label
        out.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(ids, 1):
            # dosya adlari sunucudan gelen listeden: yalnizca rakam ve alt cizgi kabul et
            assert name.replace("_", "").isdigit(), name
            dst = out / f"{name}.mp4"
            if dst.exists():
                continue
            tmp = dst.with_suffix(".part")
            try:
                urllib.request.urlretrieve(BASE + SETS[label] + dst.name, tmp)
                os.replace(tmp, dst)
            except OSError as e:
                failed.append((dst.name, str(e)))
            if i % 20 == 0:
                print(label, i, "/", len(ids), flush=True)
        print(label, "video sayisi:", len(list(out.glob("*.mp4"))), "/", len(ids))
    print("basarisiz:", failed)


if __name__ == "__main__":
    main()
