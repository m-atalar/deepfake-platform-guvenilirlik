"""Adli inceleme raporu (PDF): dosya ozeti, dosya izleri, model skorlari, karar, sinirliliklar.

Kullanim:  python src/rapor.py gorsel.jpg [cikti.pdf]     (arayuzdeki "Adli Rapor" dugmesi de bunu kullanir)
"""
import hashlib
import io
import sys
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
from PIL import ExifTags, Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from faces import ROOT
from heatmap import overlay
from provenance import describe

FONTS = Path("C:/Windows/Fonts")
NAMES = {"xception": "Xception (hazır)", "xception_ft4_aug": "Xception (ek eğitimli)", "effnb4": "EfficientNet-B4"}
VERDICTS = {
    "sahte": ("SAHTE OLMA İHTİMALİ YÜKSEK", "#b3362f", "Üç model de görseli sahte olarak değerlendirdi."),
    "gercek": ("YÜZ DEĞİŞTİRME İZİ BULUNAMADI", "#2f7d4f",
               "Üç model de yüz değiştirme izi bulmadı. Bu, görselin gerçek olduğunu kanıtlamaz."),
    "emin degilim": ("BELİRSİZ (EMİN DEĞİL)", "#b7791f", "Modeller anlaşamadı; sonuca güvenilmemelidir."),
}
LIMITS = (
    "Modeller FaceForensics++ verisinin dört yöntemiyle (Deepfakes, Face2Face, FaceSwap, NeuralTextures) "
    "eğitilmiştir. Eğitimde görülmeyen yöntemlerde güvenilirlik belirgin biçimde düşer: Celeb-DF testinde "
    "sahte karelerin yaklaşık %21'i yakalanmış, %41'i “sahte izi yok” sonucu almıştır.",
    "İnceleme tek bir yüz kırpığına dayanır; görselin diğer bölgeleri, ses ve video akışı incelenmemiştir.",
    "Modeller yapay zekâ ile üretilmiş ya da düzenlenmiş görselleri tanımak için eğitilmemiştir; denemede "
    "Gemini ile düzenlenmiş bir yüz fotoğrafı üç model tarafından da “iz yok” bulunmuştur.",
    "Yapay zekâ kaydı (C2PA / IPTC) yalnız okunmuş, dijital imzası doğrulanmamıştır. Kayıt silinebilir.",
    "Bölge haritası kaba bir ipucudur: modelin kararını hangi bölgeden çıkardığını gösterir, o bölgenin "
    "değiştirildiğini kanıtlamaz. Yüzün yalnız bir yarısı değiştirilen denemede harita doğru yarıyı "
    "yaklaşık 10 durumun 6-8'inde göstermiştir (yazı tura: 5).",
    "Bu rapor uzman incelemesine yardımcı bir ön değerlendirmedir; tek başına delil olarak kullanılamaz.",
)
_hashes = {}


def register_fonts():
    pdfmetrics.registerFont(TTFont("Segoe", str(FONTS / "segoeui.ttf")))
    pdfmetrics.registerFont(TTFont("Segoe-Bold", str(FONTS / "segoeuib.ttf")))


def weight_hash(model):
    """Hangi agirlik dosyasiyla incelendigi kayda gecsin."""
    if model not in _hashes:
        _hashes[model] = hashlib.sha256((ROOT / "models" / f"{model}_best.pth").read_bytes()).hexdigest()
    return _hashes[model]


def file_traces(path):
    """Dosyanin kendisinden okunabilen izler -> [(ad, deger)]."""
    with Image.open(path) as im:
        rows = [("Biçim", im.format), ("Çözünürlük", f"{im.width} × {im.height} piksel")]
        tables = getattr(im, "quantization", None)
        if tables:
            rows.append(("JPEG niceleme tablosu (parlaklık toplamı)", str(sum(tables[0]))))
        exif = im.getexif()
        tags = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
        if not exif:
            rows.append(("EXIF üstverisi", "Yok (silinmiş ya da hiç yazılmamış olabilir)"))
        else:
            for key, label in (("Make", "Cihaz markası"), ("Model", "Cihaz modeli"), ("DateTime", "EXIF tarihi"),
                               ("Software", "Yazılım")):
                if key in tags:
                    rows.append((label, str(tags[key])[:80]))
            rows.append(("EXIF konum bilgisi (GPS)", "Var" if "GPSInfo" in tags else "Yok"))
    return rows


def picture(bgr, max_w, max_h):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    h, w = bgr.shape[:2]
    scale = min(max_w / w, max_h / h)
    return RLImage(io.BytesIO(buf.tobytes()), w * scale, h * scale)


def build(path, result, thresholds, out):
    """path: incelenen dosya; result: analyze() ciktisi (hatasiz); out: PDF yolu."""
    register_fonts()
    path = Path(path)
    base = ParagraphStyle("n", fontName="Segoe", fontSize=9.5, leading=13)
    head = ParagraphStyle("h", parent=base, fontName="Segoe-Bold", fontSize=12, spaceBefore=10, spaceAfter=5)
    title = ParagraphStyle("t", parent=base, fontName="Segoe-Bold", fontSize=17, leading=21)
    small = ParagraphStyle("s", parent=base, fontSize=8, leading=10, textColor=colors.HexColor("#555555"))

    def table(rows, widths, header=False):
        t = Table([[Paragraph(escape(str(c)), base) for c in row] for row in rows], colWidths=widths)
        style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")), ("VALIGN", (0, 0), (-1, -1), "TOP")]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")))
        t.setStyle(TableStyle(style))
        return t

    verdict, color, explain = VERDICTS[result["karar"]]
    if result["kaynak"]["yz"]:
        verdict, color = "YAPAY ZEKÂ KAYDI VAR", "#6b46a8"
        explain = f"{describe(result['kaynak'])} Aşağıdaki model sonuçları yalnız yüz değiştirme izini arar."
    banner = Table([[Paragraph(f"<b>{verdict}</b><br/>{explain}",
                               ParagraphStyle("b", parent=base, textColor=colors.white, fontSize=11, leading=16))]],
                   colWidths=[174 * mm])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(color)),
                                ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 9)]))

    heat = result["harita"]
    cells = [picture(result["gorsel"], 82 * mm, 62 * mm), picture(result["yuz"], 42 * mm, 42 * mm)]
    captions = ["İncelenen görsel", "Modellerin baktığı yüz"]
    if heat is not None:
        cells.append(picture(overlay(result["yuz"], heat), 42 * mm, 42 * mm))
        captions.append("“Sahte” diyen modellerin baktığı bölge")
    images = Table([cells, [Paragraph(c, small) for c in captions]],
                   colWidths=[86 * mm] + [44 * mm] * (len(cells) - 1), hAlign="LEFT")
    images.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))

    scores = [["Model", "Skor (0 gerçek – 1 sahte)", "Karar eşiği", "Oy"]]
    for m, p in result["skorlar"].items():
        scores.append([NAMES[m], f"{p:.3f}", f"{thresholds[m]:.3f}", "sahte" if p > thresholds[m] else "gerçek"])

    platform = result["platform"]
    traces = file_traces(path)
    traces.append(("Platform izi", f"JPEG tablosu {platform} çıktısıyla aynı (kesin kanıt değildir)" if platform
                   else "WhatsApp / Telegram JPEG tablosuyla eşleşmiyor"))

    traces.append(("İçerik kimliği (C2PA / IPTC)", describe(result["kaynak"])))

    story = [
        Paragraph("Görsel Deepfake İnceleme Raporu", title),
        Paragraph(f"Rapor tarihi: {datetime.now():%d.%m.%Y %H:%M} (inceleme bilgisayarının saati)", small),
        Spacer(1, 5 * mm), banner,
        Paragraph("1. İncelenen dosya (delil bütünlüğü)", head),
        table([["Dosya adı", path.name], ["Boyut", f"{result['boyut']:,} bayt".replace(",", ".")],
               ["SHA-256", result["sha256"]]], [42 * mm, 132 * mm]),
        Paragraph("Özet, incelenen baytlardan hesaplanmıştır. Dosya yalnızca okunmuş, değiştirilmemiştir.", small),
        Paragraph("2. Dosya izleri", head),
        table(traces, [70 * mm, 104 * mm]),
        KeepTogether([Paragraph("3. Görsel inceleme", head), images]),
        KeepTogether([Paragraph("4. Model sonuçları", head),
                      table(scores, [60 * mm, 55 * mm, 32 * mm, 27 * mm], header=True),
                      Paragraph("Karar kuralı: üç model aynı fikirdeyse sonuç verilir, aksi halde belirsiz. "
                                "Eşikler ayrı bir doğrulama veri setiyle belirlenmiştir.", small)]),
        KeepTogether([Paragraph("5. Kullanılan model ağırlıkları (SHA-256)", head),
                      table([[NAMES[m], weight_hash(m)] for m in result["skorlar"]], [42 * mm, 132 * mm])]),
        KeepTogether([Paragraph("6. Sınırlılıklar", head),
                      *[Paragraph(f"• {escape(text)}", base) for text in LIMITS]]),
    ]
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                      bottomMargin=16 * mm, title="Deepfake inceleme raporu").build(story)


def main(argv):
    from analyze import analyze, load_models
    from reliability import thresholds

    path = Path(argv[0])
    out = Path(argv[1]) if len(argv) > 1 else path.with_name(f"{path.stem}_rapor.pdf")
    thr = thresholds()
    result = analyze(path, load_models(), thr)
    if "hata" in result:
        sys.exit(f"Rapor uretilemedi: {result['hata']}")
    build(path, result, thr, out)
    print("yazildi:", out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Kullanim: python src/rapor.py gorsel.jpg [cikti.pdf]")
    main(sys.argv[1:])
