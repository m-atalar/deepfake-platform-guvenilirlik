"""H4: zincirleme paylasim icin 100 gorsellik alt kume (kaynak ve etikete gore dengeli).

Ilk paylasim ciktilari (testset/whatsapp, testset/telegram) yeniden gonderilir.
Cikti: testset/zincir_gonderilecek/<tur>/imgNNN.jpg, testset/zincir_idler.csv,
       testset/zincir_<tur>_indirilen/ (bos, indirilenler icin)
Indirme sonrasi eslestirme: match_platform.py zincir_wa_wa (vb.)
"""
import csv
import random
import shutil

from faces import ROOT

SEED = 42
QUOTA = {("ffpp", "0"): 33, ("ffpp", "1"): 33, ("celebdf", "0"): 17, ("celebdf", "1"): 17}
# tur adi -> yeniden gonderilecek surum
ROUNDS = {"wa_wa": "whatsapp", "wa_tg": "whatsapp", "tg_wa": "telegram"}


def main():
    ts = ROOT / "testset"
    meta = list(csv.DictReader(open(ts / "manifest.csv", encoding="utf-8")))
    rng = random.Random(SEED)
    picked = []
    for (source, label), n in QUOTA.items():
        picked += rng.sample([r["id"] for r in meta if r["source"] == source and r["label"] == label], n)
    picked.sort()
    (ts / "zincir_idler.csv").write_text("id\n" + "\n".join(picked) + "\n", encoding="utf-8")

    for name, version in ROUNDS.items():
        out = ts / "zincir_gonderilecek" / name
        out.mkdir(parents=True, exist_ok=True)
        files = {p.stem: p for p in (ts / version).iterdir()}
        for i in picked:
            shutil.copy(files[i], out / files[i].name)
        (ts / f"zincir_{name}_indirilen").mkdir(exist_ok=True)
        print(name, len(list(out.iterdir())))


if __name__ == "__main__":
    main()
