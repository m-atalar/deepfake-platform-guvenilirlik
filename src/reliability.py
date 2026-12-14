"""H4: uc modelin oy birligine dayanan "emin degilim" kurali ve degerlendirmesi.

Kural (sonuclara bakilmadan sabitlendi): her model kendi dogrulama esigiyle oy verir;
hepsi "sahte" -> sahte, hepsi "gercek" -> gercek, aksi halde emin degilim.
Kullanim:  python src/reliability.py
Cikti:  results/h4_esikler.json, results/h4_uyari.csv
"""
import csv
import json

import numpy as np
from sklearn.metrics import roc_curve

from faces import ROOT

# model adi -> sonuc dosyasi on eki
MODELS = {"xception": "", "xception_ft4_aug": "xception_ft4_aug_", "effnb4": "effnb4_"}
RESULTS = ROOT / "results"
THRESHOLDS = RESULTS / "h4_esikler.json"
SETS = ("testset_original", "testset_whatsapp", "testset_telegram", "ffpp_df_c23_test", "celebdf_v2_test")


def effnb4_threshold():
    """train.py ile ayni yontem: dogrulama (clean, wa, tg) uzerinde dengeli dogrulugu en yuksek esik."""
    from detector import load_model, predict

    files, y = [], []
    for label, name in ((0, "real"), *((1, f) for f in ("fake", "Face2Face", "FaceSwap", "NeuralTextures"))):
        for p in sorted((ROOT / "data_crops" / "val" / name).glob("*/*.png")):
            files.append(str(p))
            y.append(label)
    fpr, tpr, thr = roc_curve(y, predict(load_model("effnb4"), files))
    return float(thr[np.argmax(tpr - fpr)])


def thresholds():
    if not THRESHOLDS.exists():
        rows = list(csv.DictReader(open(RESULTS / "h3b_dogrulama.csv", encoding="utf-8")))

        def best(arm):
            return float(max((r for r in rows if r["kol"] == arm), key=lambda r: float(r["auc_ort"]))["esik"])

        values = {"xception": best("hazir"), "xception_ft4_aug": best("aug"), "effnb4": round(effnb4_threshold(), 5)}
        THRESHOLDS.write_text(json.dumps(values, indent=1), encoding="utf-8")
    return json.loads(THRESHOLDS.read_text(encoding="utf-8"))


def decide(probs, thr):
    votes = {probs[m] > thr[m] for m in MODELS}
    return "emin degilim" if len(votes) > 1 else ("sahte" if votes.pop() else "gercek")


def main():
    thr = thresholds()
    print("esikler:", thr)
    out = []
    for name in SETS:
        data = {m: list(csv.DictReader(open(RESULTS / f"{p}{name}.csv", encoding="utf-8")))
                for m, p in MODELS.items()}
        key = lambda r: (r.get("id") or r["video"], r.get("frame", ""))
        probs = {m: {key(r): float(r["p_fake"]) for r in rows} for m, rows in data.items()}
        keys = [key(r) for r in data["xception"]]
        y = np.array([int(r["label"]) for r in data["xception"]])
        votes = {m: np.array([probs[m][k] > thr[m] for k in keys]) for m in MODELS}
        agree = (votes["xception"] == votes["xception_ft4_aug"]) & (votes["xception"] == votes["effnb4"])
        for method, pred, decided in [(m, votes[m], np.ones(len(y), bool)) for m in MODELS] + \
                [("oy_birligi", votes["xception"], agree)]:
            real, fake = y == 0, y == 1
            row = [name, method, len(y), decided.mean(), (pred == fake)[decided].mean(),
                   (pred & decided)[real].mean(), (~pred & decided)[fake].mean(),
                   (pred & decided)[fake].mean(), (~decided).mean()]
            out.append(row[:3] + [round(float(v), 4) for v in row[3:]])
            print(f"{name:18s} {method:16s} karar_orani={row[3]:.3f} karar_dogrulugu={row[4]:.3f} "
                  f"gercege_sahte={row[5]:.3f} sahteye_gercek={row[6]:.3f}")
    with open(RESULTS / "h4_uyari.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["veri", "yontem", "n", "karar_orani", "karar_dogrulugu", "gercege_sahte_orani",
                    "sahteye_gercek_orani", "sahte_yakalama", "emin_degilim_orani"])
        w.writerows(out)


if __name__ == "__main__":
    main()
