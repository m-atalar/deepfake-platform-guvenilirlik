"""Rapor grafikleri ve veri seti tablosu (results/ altindaki sayilardan).

Kullanim:  python src/report_assets.py
Cikti:  results/grafikler/*.png, testset/veri_seti.csv
"""
import csv

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from faces import ROOT

matplotlib.use("Agg")
RESULTS = ROOT / "results"
OUT = RESULTS / "grafikler"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"  # sabit sira
VERSIONS = ("original", "whatsapp", "telegram")
VERSION_LABELS = ("Orijinal", "WhatsApp", "Telegram")
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def read(name):
    return list(csv.DictReader(open(RESULTS / name, encoding="utf-8")))


def tidy(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bars(ax, groups, series, fmt):
    """series: [(ad, renk, degerler)] -> gruplu cubuk, her cubugun ustunde deger."""
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for i, (name, color, values) in enumerate(series):
        b = ax.bar(x + (i - (len(series) - 1) / 2) * width, values, width, color=color, label=name,
                   edgecolor="white", linewidth=1.5)
        ax.bar_label(b, labels=[fmt(v) for v in values], fontsize=8, padding=2, color=INK)
    ax.set_xticks(x, groups)


def save(fig, name, note):
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED)
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("yazildi:", name)


def auc_chart():
    rows = {(r["altkume"], r["model"], r["surum"], r["olcu"]): r for r in read("istatistik.csv")}
    aug = {(r["veri"], r["model"], r["esik_kurali"], r["olcu"]): r for r in read("h3b_karsilastirma.csv")}
    series = [("Xception (hazır)", BLUE, [rows["tumu", "xception", v, "auc"] for v in VERSIONS]),
              ("EfficientNet-B4 (hazır)", ORANGE, [rows["tumu", "effnb4", v, "auc"] for v in VERSIONS]),
              ("Xception (sıkıştırmalı ek eğitim)", AQUA, [aug[f"testset_{v}_tumu", "aug", "0.5", "auc"] for v in VERSIONS])]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(VERSIONS))
    for i, (name, color, data) in enumerate(series):
        pos = x + (i - 1) * 0.22
        value = np.array([float(r["deger"]) for r in data])
        err = [value - [float(r["alt"]) for r in data], np.array([float(r["ust"]) for r in data]) - value]
        ax.errorbar(pos, value, yerr=err, fmt="o", ms=8, color=color, elinewidth=2, capsize=0, label=name)
        for px, v in zip(pos, value):
            ax.annotate(f"{v:.3f}".replace(".", ","), (px, v), xytext=(6, -3), textcoords="offset points", fontsize=8)
    ax.set_xticks(x, VERSION_LABELS)
    ax.set_ylim(0.84, 0.98)
    ax.set_xlim(-0.5, 2.6)
    tidy(ax, "Paylaşım sonrası AUC (300 görsel)")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "1_auc.png", "Çubuklar %95 güven aralığı. Dikey eksen 0'dan başlamıyor.")


def decision_chart():
    single = {(r["veri"], r["model"], r["esik_kurali"], r["olcu"]): float(r["deger"])
              for r in read("h3b_karsilastirma.csv")}
    vote = {(r["veri"], r["yontem"]): r for r in read("h4_uyari.csv")}
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.6))
    for ax, measure, column, title in (
            (axes[0], "yanlis_alarm", "gercege_sahte_orani", "Gerçek görsele “sahte” deme (%) — düşük iyi"),
            (axes[1], "sahte_yakalama", "sahte_yakalama", "Sahte görseli yakalama (%) — yüksek iyi")):
        series = [(name, color, [100 * single[f"testset_{v}_tumu", model, rule, measure] for v in VERSIONS])
                  for name, color, model, rule in (("Hazır, eşik 0,5", BLUE, "hazir", "0.5"),
                                                   ("Hazır, ayarlı eşik", ORANGE, "hazir", "dogrulama"),
                                                   ("Ek eğitimli, ayarlı eşik", AQUA, "aug", "dogrulama"))]
        series.append(("Üç model oy birliği", YELLOW,
                       [100 * float(vote[f"testset_{v}", "oy_birligi"][column]) for v in VERSIONS]))
        bars(ax, VERSION_LABELS, series, lambda v: f"{v:.0f}")
        ax.set_ylim(0, 108)
        tidy(ax, title)
    axes[1].legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2)
    save(fig, "2_kararlar.png", "Oranlar tüm görseller üzerinden. Oy birliğinde “emin değilim” (yaklaşık %15-17) ne yakalama ne yanlış alarm sayıldı.")


def method_chart():
    if not (RESULTS / "yontemler_ozet.csv").exists():
        return
    rows = {(r["yontem"], r["model"]): r for r in read("yontemler_ozet.csv")}
    methods = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
    series = [(name, color, [float(rows[m, key]["auc"]) for m in methods])
              for name, color, key in (("Xception (hazır)", BLUE, "xception"),
                                       ("EfficientNet-B4", ORANGE, "effnb4"),
                                       ("Ek eğitim: yalnız Deepfakes", AQUA, "xception_ft_aug"),
                                       ("Ek eğitim: dört yöntem", YELLOW, "xception_ft4_aug"))]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    bars(ax, methods, series, lambda v: f"{v:.2f}".replace(".", ","))
    ax.set_ylim(0, 1.12)
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle="--")
    tidy(ax, "Sahtecilik yöntemine göre AUC (FF++ test, c23)")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "3_yontemler.png", "Kesikli çizgi: rastgele tahmin (0,5). Her iki ek eğitim de sıkıştırma farkındalıklı.")


def share_chart():
    """H4: paylasim sayisina gore AUC (100 gorsellik alt kume; ayni sayidaki siralarin ortalamasi)."""
    from sklearn.metrics import roc_auc_score

    ids = [r["id"] for r in read("testset_zincir_wa_wa.csv")]
    steps = (("original",), ("whatsapp", "telegram"), ("zincir_wa_wa", "zincir_wa_tg", "zincir_tg_wa"))

    def auc(prefix, version):
        rows = {r["id"]: r for r in read(f"{prefix}testset_{version}.csv")}
        return roc_auc_score([int(rows[i]["label"]) for i in ids], [float(rows[i]["p_fake"]) for i in ids])

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, color, prefix in (("Xception (hazır)", BLUE, ""), ("EfficientNet-B4 (hazır)", ORANGE, "effnb4_"),
                                ("Xception (sıkıştırmalı ek eğitim)", AQUA, "xception_ft4_aug_")):
        values = [np.mean([auc(prefix, v) for v in group]) for group in steps]
        ax.plot(range(3), values, "-o", lw=2, ms=8, color=color, label=name)
        ax.annotate(f"{values[-1]:.3f}".replace(".", ","), (2, values[-1]), xytext=(10, {BLUE: 2, ORANGE: -9}.get(color, -3)),
                    textcoords="offset points", fontsize=8)
    ax.set_xticks(range(3), ("Paylaşılmamış", "1 paylaşım", "2 paylaşım"))
    ax.set_xlim(-0.25, 2.4)
    ax.set_ylim(0.84, 0.98)
    tidy(ax, "Paylaşım sayısına göre AUC (100 görsel)")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "4_paylasim_sayisi.png", "WhatsApp/Telegram sıralarının ortalaması. Dikey eksen 0'dan başlamıyor.")


def dataset_table():
    ts = ROOT / "testset"
    meta = list(csv.DictReader(open(ts / "manifest.csv", encoding="utf-8")))
    steps = {"original": "", "whatsapp": "WhatsApp", "telegram": "Telegram",
             "zincir_wa_wa": "WhatsApp>WhatsApp", "zincir_wa_tg": "WhatsApp>Telegram",
             "zincir_tg_wa": "Telegram>WhatsApp"}
    out = []
    for folder, order in steps.items():
        files = {p.stem: p for p in (ts / folder).iterdir()}
        for r in meta:
            p = files.get(r["id"])
            if p is None:
                continue
            with Image.open(p) as im:
                w, h = im.size
            out.append([r["id"], "sahte" if r["label"] == "1" else "gercek", r["source"], r["video"], r["frame"],
                        order or "yok", order.count(">") + 1 if order else 0, p.relative_to(ROOT).as_posix(),
                        round(p.stat().st_size / 1024, 1), w, h])
    with open(ts / "veri_seti.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "etiket", "kaynak", "video", "kare", "islem_sirasi", "paylasim_sayisi", "dosya",
                    "boyut_kb", "genislik", "yukseklik"])
        w.writerows(out)
    print("veri_seti.csv satir:", len(out))


def main():
    OUT.mkdir(exist_ok=True)
    auc_chart()
    decision_chart()
    method_chart()
    share_chart()
    dataset_table()


if __name__ == "__main__":
    main()
