"""Sikistirma ve platform izi: dosya WhatsApp ya da Telegram'dan gecmis mi?

Tek bir isarete guvenilmez. WhatsApp'in niceleme tablosu standart JPEG kalite 92 ile ayni oldugu icin
tablo tek basina WhatsApp'i gostermez; ornekleme, kodlama bicimi, renk profili ve boyut siniri da aranir.
Referans izler gercek platform ciktilarindan okunur:  python src/sikistirma.py  -> results/platform_izleri.json
"""
import io
import json
import re

from PIL import Image, JpegImagePlugin

from models_info import ROOT

REFS = ROOT / "results" / "platform_izleri.json"
LABELS = {"whatsapp": "WhatsApp", "telegram": "Telegram"}
NAME_PATTERNS = {"whatsapp": re.compile(r"whatsapp image|^IMG-\d{8}-WA\d+", re.I),
                 "telegram": re.compile(r"^photo_(\d+_)?\d{4}-\d\d-\d\d", re.I)}
SAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}
_refs = None
_standard = {}


def _tables(im):
    return [list(map(int, im.quantization[k])) for k in sorted(im.quantization)]


def _standard_sums():
    """Standart JPEG kalitesi (1-100) -> parlaklik tablosu toplami."""
    if not _standard:
        dot = Image.new("RGB", (8, 8))
        for q in range(1, 101):
            buf = io.BytesIO()
            dot.save(buf, "JPEG", quality=q)
            _standard[q] = sum(Image.open(buf).quantization[0])
    return _standard


def traits(data):
    """Dosya baytlari -> olculen ozellikler."""
    with Image.open(io.BytesIO(data)) as im:
        t = {"bicim": im.format, "en": im.width, "boy": im.height, "exif": len(im.getexif()),
             "icc": len(im.info.get("icc_profile") or b"")}
        if im.format == "JPEG":
            t["tablo"] = _tables(im)
            t["ornekleme"] = SAMPLING.get(JpegImagePlugin.get_sampling(im), "diğer")
            t["asamali"] = bool(im.info.get("progressive"))
            total = sum(t["tablo"][0])
            t["kalite"] = min(_standard_sums(), key=lambda q: abs(_standard_sums()[q] - total))
    return t


def refs():
    global _refs
    if _refs is None:
        _refs = json.loads(REFS.read_text(encoding="utf-8"))
    return _refs


def inspect(data, name=""):
    """-> {"platform", "guc", "satirlar", ...}. guc: "guclu" (tum teknik izler), "zayif" (yalniz dosya adi), "yok"."""
    t = traits(data)
    long_side = max(t["en"], t["boy"])
    jpeg = t["bicim"] == "JPEG"
    match = {}
    for p, ref in refs().items():
        match[p] = {
            "tablo": jpeg and t["tablo"] == ref["tablo"],
            "ornekleme": jpeg and t["ornekleme"] == ref["ornekleme"],
            "asamali": jpeg and t["asamali"] == ref["asamali"],
            "boyut": long_side <= ref["uzun_kenar"],
            "exif": t["exif"] == 0,
        }
        if ref["icc"] is not None:  # profil o platformun butun ciktilarinda ayniysa
            match[p]["icc"] = t["icc"] == ref["icc"]
    strong = [p for p, m in match.items() if all(m.values())]
    named = [p for p, rx in NAME_PATTERNS.items() if rx.search(name)]
    platform, power = (strong[0], "guclu") if strong else (named[0], "zayif") if named else (None, "yok")
    label = LABELS.get(platform)
    # WhatsApp -> Telegram: Telegram kucuk gorseli yeniden kodlamadan yalniz asamali bicime ceviriyor; WhatsApp'in
    # tablosu ve profili kaliyor (100 zincir dosyasinin 87'si boyle; kalan 13'u kucultuldugu icin Telegram izi tasiyor)
    wa = match["whatsapp"]
    if jpeg and t["asamali"] and long_side <= refs()["telegram"]["uzun_kenar"] and \
            all(v for k, v in wa.items() if k != "asamali"):
        platform, power, label = "whatsapp", "guclu", "WhatsApp → Telegram"

    r = refs()

    def row(title, key, value, expected):
        return {"ad": title, "deger": value, **{p: {"beklenen": expected(r[p]), "uyar": match[p].get(key)} for p in r}}

    mode = {True: "Aşamalı", False: "Sıralı"}
    rows = [
        row("JPEG kalite düzeyi (tablo)", "tablo", f"≈ %{t['kalite']}" if jpeg else "JPEG değil",
            lambda x: f"≈ %{x['kalite']}"),
        row("Renk örneklemesi", "ornekleme", t.get("ornekleme", "–"), lambda x: x["ornekleme"]),
        row("Kodlama biçimi", "asamali", mode[t["asamali"]] if jpeg else "–", lambda x: mode[x["asamali"]]),
        row("Renk profili", "icc", f"{t['icc']} bayt" if t["icc"] else "Yok",
            lambda x: "Değişken" if x["icc"] is None else f"{x['icc']} bayt" if x["icc"] else "Yok"),
        row("Uzun kenar", "boyut", f"{long_side} px", lambda x: f"en çok {x['uzun_kenar']} px"),
        row("Çekim bilgisi (EXIF)", "exif", "Var" if t["exif"] else "Yok", lambda x: "Silinir"),
    ]
    return {"platform": platform, "ad": label, "guc": power, "satirlar": rows,
            "kalite": t.get("kalite"), "bicim": t["bicim"], "en": t["en"], "boy": t["boy"], "exif": t["exif"]}


def build_refs():
    """Pilot + 300'luk setteki gercek ciktilardan referans izleri cikarir; hepsinde ayni olmayan iz yazilmaz."""
    out = {}
    for p in LABELS:
        files = sorted((ROOT / "pilot" / p).iterdir()) + sorted((ROOT / "testset" / p).iterdir())
        ts = [traits(f.read_bytes()) for f in files]
        for key in ("tablo", "ornekleme", "asamali"):
            assert all(t[key] == ts[0][key] for t in ts), (p, key)
        icc = {t["icc"] for t in ts}
        out[p] = {**{k: ts[0][k] for k in ("tablo", "ornekleme", "asamali", "kalite")},
                  "icc": icc.pop() if len(icc) == 1 else None,
                  "uzun_kenar": max(max(t["en"], t["boy"]) for t in ts), "dosya_sayisi": len(ts)}
    REFS.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")


def check():
    """Referans izler yeterince ayirt edici mi? Gercek platform dosyalari + platformdan gecmemis JPEG'ler."""
    def count(label, items):
        got = {}
        for data in items:
            r = inspect(data)
            k = r["ad"] if r["guc"] == "guclu" else "iz yok"
            got[k] = got.get(k, 0) + 1
        print(f"{label:42s} {got}")

    ts = ROOT / "testset"
    for d in ("whatsapp", "telegram", "zincir_wa_wa", "zincir_wa_tg", "zincir_tg_wa"):
        count(d, (f.read_bytes() for f in sorted((ts / d).iterdir())))
    count("pilot orijinalleri (platformsuz)", (f.read_bytes() for f in sorted((ROOT / "pilot" / "original").iterdir())))
    originals = sorted((ts / "original").iterdir())[:100]
    for q in (80, 92):
        def jpegs():
            for f in originals:
                buf = io.BytesIO()
                Image.open(f).convert("RGB").save(buf, "JPEG", quality=q)
                yield buf.getvalue()
        count(f"platformsuz, standart JPEG kalite {q}", jpegs())


if __name__ == "__main__":
    build_refs()
    check()
