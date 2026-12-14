"""H3 karsilastirmasi: hazir Xception / ek egitim (clean) / ek egitim (aug).

Esikler: 0,5 ve her modelin dogrulama bolumunde secilen esigi (results/h3_dogrulama.csv).
testset icin grup bazli eslestirilmis bootstrap; fark hazir modele gore.
python src/compare_h3.py 4yontem : dort yontemli modeller (h3b_dogrulama.csv -> h3b_karsilastirma.csv)
"aug_eksi_clean" satirlari: sikistirmali egitim - kontrol AUC farki.
Cikti: results/h3_karsilastirma.csv
"""
import csv
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from compare_stats import N_BOOT, ROOT, SEED, group_of

FOUR = sys.argv[1:] == ["4yontem"]
RUN, LOG, OUT = (("ft4", "h3b_dogrulama.csv", "h3b_karsilastirma.csv") if FOUR
                 else ("ft", "h3_dogrulama.csv", "h3_karsilastirma.csv"))
MODELS = {"hazir": "", "clean": f"xception_{RUN}_clean_", "aug": f"xception_{RUN}_aug_"}
VERSIONS = ("original", "whatsapp", "telegram")
NAMES = ("auc", "dogruluk", "sahte_yakalama", "yanlis_alarm")
RESULTS = ROOT / "results"


def read(name):
    return list(csv.DictReader(open(RESULTS / name, encoding="utf-8")))


def thresholds():
    rows = read(LOG)
    return {m: float(max((r for r in rows if r["kol"] == m), key=lambda r: float(r["auc_ort"]))["esik"])
            for m in MODELS}


def metrics(y, p, thr):
    fake = p > thr
    return np.array([roc_auc_score(y, p), (fake == y).mean(), fake[y == 1].mean(), fake[y == 0].mean()])


def main():
    thr = thresholds()
    print("dogrulama esikleri:", thr)
    pairs = json.loads((ROOT / "models" / "ffpp_test.json").read_text())
    ffpp_pair = {v: a for a, b in pairs for v in (a, b)}
    meta = list(csv.DictReader(open(ROOT / "testset" / "manifest.csv", encoding="utf-8")))
    y = np.array([int(r["label"]) for r in meta])
    source = np.array([r["source"] for r in meta])
    group = np.array([group_of(r, ffpp_pair) for r in meta])
    out = []

    def add(dataset, model, rule, t, values, ci=None):
        for k, name in enumerate(NAMES):
            extra = ["", "", "", "", ""] if ci is None else [round(float(a[k]), 4) for a in ci]
            out.append([dataset, model, rule, round(t, 3), name, round(float(values[k]), 4), *extra])

    def add_diff(dataset, draws, value):
        low, high = np.percentile(draws, [2.5, 97.5])
        out.append([dataset, "aug_eksi_clean", "", "", "auc", round(float(value), 4), round(float(low), 4),
                    round(float(high), 4), "", "", ""])

    for ver in VERSIONS:
        scores = {}
        for m, prefix in MODELS.items():
            p = {r["id"]: float(r["p_fake"]) for r in read(f"{prefix}testset_{ver}.csv")}
            scores[m] = np.array([p[r["id"]] for r in meta])
        for subset in ("tumu", "ffpp", "celebdf"):
            sel = np.arange(len(meta)) if subset == "tumu" else np.flatnonzero(source == subset)
            groups = [sel[group[sel] == g] for g in np.unique(group[sel])]
            rng = np.random.default_rng(SEED)
            draws = [np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
                     for _ in range(N_BOOT)]
            for rule in ("0.5", "dogrulama"):
                t = {m: 0.5 if rule == "0.5" else thr[m] for m in MODELS}
                boot = {m: np.array([metrics(y[i], scores[m][i], t[m]) for i in draws]) for m in MODELS}
                base = metrics(y[sel], scores["hazir"][sel], t["hazir"])
                for m in MODELS:
                    point = metrics(y[sel], scores[m][sel], t[m])
                    ci = [*np.percentile(boot[m], [2.5, 97.5], axis=0), point - base,
                          *np.percentile(boot[m] - boot["hazir"], [2.5, 97.5], axis=0)]
                    add(f"testset_{ver}_{subset}", m, rule, t[m], point, ci)
                if rule == "0.5":
                    add_diff(f"testset_{ver}_{subset}", boot["aug"][:, 0] - boot["clean"][:, 0],
                             roc_auc_score(y[sel], scores["aug"][sel]) - roc_auc_score(y[sel], scores["clean"][sel]))

    for dataset in ("ffpp_df_c23_test", "celebdf_v2_test"):
        for m, prefix in MODELS.items():
            rows = read(f"{prefix}{dataset}.csv")
            yy = np.array([int(r["label"]) for r in rows])
            pp = np.array([float(r["p_fake"]) for r in rows])
            for rule, t in (("0.5", 0.5), ("dogrulama", thr[m])):
                add(f"{dataset}_kare", m, rule, t, metrics(yy, pp, t))
        # kare AUC farki icin video bazinda bootstrap
        data = {m: read(f"{prefix}{dataset}.csv") for m, prefix in MODELS.items()}
        video = np.array([r["video"] for r in data["hazir"]])
        yy = np.array([int(r["label"]) for r in data["hazir"]])
        pp = {m: np.array([float(r["p_fake"]) for r in rows]) for m, rows in data.items()}
        assert all([r["video"] for r in rows] == list(video) for rows in data.values())
        groups = [np.flatnonzero(video == v) for v in np.unique(video)]
        rng = np.random.default_rng(SEED)
        draws = [np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])
                 for _ in range(N_BOOT)]
        auc = {m: np.array([roc_auc_score(yy[i], pp[m][i]) for i in draws]) for m in MODELS}
        for a, b in (("aug", "hazir"), ("aug", "clean")):
            low, high = np.percentile(auc[a] - auc[b], [2.5, 97.5])
            diff = roc_auc_score(yy, pp[a]) - roc_auc_score(yy, pp[b])
            out.append([f"{dataset}_kare", f"{a}_eksi_{b}", "", "", "auc", round(float(diff), 4),
                        round(float(low), 4), round(float(high), 4), "", "", ""])

    with open(RESULTS / OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["veri", "model", "esik_kurali", "esik", "olcu", "deger", "alt", "ust",
                    "fark_hazira_gore", "fark_alt", "fark_ust"])
        w.writerows(out)

    for r in out:
        if "_eksi_" in r[1]:
            print(f"{r[0]:28s} {r[1]:15s} {r[5]:+.4f} [{r[6]:+.4f}, {r[7]:+.4f}]")

    table = {(r[0], r[1], r[2], r[4]): r for r in out}
    for data in [f"testset_{v}_{s}" for v in VERSIONS for s in ("tumu", "celebdf", "ffpp")] + \
            ["ffpp_df_c23_test_kare", "celebdf_v2_test_kare"]:
        for rule in ("0.5", "dogrulama"):
            for m in MODELS:
                r = {n: table[data, m, rule, n] for n in NAMES}
                line = f"{data:28s} {rule:9s} {m:5s} " + " ".join(f"{n[:6]}={r[n][5]:.3f}" for n in NAMES)
                if m != "hazir" and r["auc"][8] != "":
                    for n in ("auc", "dogruluk"):
                        line += f" d{n[:3]}={r[n][8]:+.3f}[{r[n][9]:+.3f},{r[n][10]:+.3f}]"
                print(line)


if __name__ == "__main__":
    main()
