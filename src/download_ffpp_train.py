"""FF++ resmi egitim ve dogrulama bolumlerindeki (splits/train.json, val.json) c23 videolarini indirir.

Kullanim sartlari kullanici tarafindan 06.12.2026'da kabul edildi.
Cikti: data_ffpp_train/{train,val}/{real,fake,Face2Face,FaceSwap,NeuralTextures}/*.mp4
(fake = Deepfakes)
data_ffpp/ icinde zaten bulunan videolar indirilmez, kopyalanir.
"""
import json
import os
import shutil
import socket
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from awake import keep_awake
from download_ffpp_test import BASE, ROOT, SETS

SPLITS = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/"
LIMIT = 4.8e9  # kullanicinin siniri 5 GB (calistirma basina)
METHODS = ("Face2Face", "FaceSwap", "NeuralTextures")
SOURCES = {**SETS, **{m: f"manipulated_sequences/{m}/c23/videos/" for m in METHODS}}
downloaded = 0


def pairs_of(split):
    path = ROOT / "models" / f"ffpp_{split}.json"
    if not path.exists():
        urllib.request.urlretrieve(SPLITS + f"{split}.json", path)
    return json.loads(path.read_text())


def fetch(job):
    global downloaded
    label, dst = job
    if dst.exists():
        return None
    local = ROOT / "data_ffpp" / SOURCES[label] / dst.name
    if local.exists():
        shutil.copy(local, dst)
        return None
    if downloaded > LIMIT:
        return dst.name, "indirme siniri"
    tmp = dst.with_suffix(".part")
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(BASE + SOURCES[label] + dst.name, tmp)
            os.replace(tmp, dst)
            downloaded += dst.stat().st_size
            return None
        except OSError as e:
            error = str(e)
    return dst.name, error


def main():
    keep_awake()
    socket.setdefaulttimeout(60)
    used = {i for p in json.loads((ROOT / "models" / "ffpp_test.json").read_text()) for i in p}
    jobs = []
    for split in ("val", "train"):
        pairs = pairs_of(split)
        assert not used & {i for p in pairs for i in p}, f"{split} bolumu baska bolumle cakisiyor"
        used |= {i for p in pairs for i in p}
        fakes = [n for a, b in pairs for n in (f"{a}_{b}", f"{b}_{a}")]
        names = {"real": [i for p in pairs for i in p], "fake": fakes, **{m: fakes for m in METHODS}}
        for label, ids in names.items():
            out = ROOT / "data_ffpp_train" / split / label
            out.mkdir(parents=True, exist_ok=True)
            for name in ids:
                assert name.replace("_", "").isdigit(), name
                jobs.append((label, out / f"{name}.mp4"))
    print("toplam video:", len(jobs), flush=True)
    failed = []
    with ThreadPoolExecutor(4) as pool:
        for n, result in enumerate(pool.map(fetch, jobs), 1):
            if result:
                failed.append(result)
            if n % 100 == 0:
                print(f"{n}/{len(jobs)} indirilen {downloaded / 1e9:.2f} GB", flush=True)
    print(f"bitti: indirilen {downloaded / 1e9:.2f} GB, basarisiz {len(failed)}: {failed[:10]}")


if __name__ == "__main__":
    main()
