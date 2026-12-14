"""Masaustu arayuzu: gorsel sec -> uc modelin skoru + guvenilirlik uyarisi.

Calistirma: UYGULAMA.bat cift tikla   (ya da: python src/app.py [gorsel])
Islem tamamen yerelde yapilir, gorsel hicbir yere gonderilmez.
"""
import os
import sys
import threading
from pathlib import Path
from tkinter import filedialog

if sys.stdout is None:  # pythonw: konsol yok
    sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")

import customtkinter as ctk
import cv2
from PIL import Image

MUTED = "#9aa4b2"
CARD = "#1b212c"
BG = "#11151c"
STYLE = {  # karar -> (renk, baslik, aciklama)
    "sahte": ("#b3362f", "SAHTE OLMA İHTİMALİ YÜKSEK", "Yüz değiştirme izi: üç model de aynı fikirde."),
    "gercek": ("#2f7d4f", "YÜZ DEĞİŞTİRME İZİ YOK", "Gerçek demek değildir; yapay zekâ düzenlemesi ayrı konu."),
    "yz": ("#6b46a8", "YAPAY ZEKÂ KAYDI VAR", ""),
    "emin degilim": ("#b7791f", "EMİN DEĞİLİM", "Modeller anlaşamadı; bu sonuca güvenmeyin."),
    "hata": ("#4a5263", "DEĞERLENDİRİLEMEDİ", ""),
    "bekle": ("#2b3342", "BİR GÖRSEL SEÇİN", "Yüzün net göründüğü bir fotoğraf kullanın."),
}
NAMES = {"xception": "Xception (hazır)", "xception_ft4_aug": "Xception (ek eğitimli)", "effnb4": "EfficientNet-B4"}
BAR_W, BAR_H = 380, 14


def picture(bgr, box):
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    scale = min(box[0] / img.width, box[1] / img.height)
    return ctk.CTkImage(img, size=(max(1, int(img.width * scale)), max(1, int(img.height * scale))))


class ScoreRow(ctk.CTkFrame):
    def __init__(self, master, name):
        super().__init__(master, fg_color="transparent")
        ctk.CTkLabel(self, text=name, font=("Segoe UI", 13, "bold")).grid(row=0, column=0, sticky="w")
        self.value = ctk.CTkLabel(self, text="–", text_color=MUTED, font=("Segoe UI", 13))
        self.value.grid(row=0, column=1, sticky="e")
        self.bar = ctk.CTkCanvas(self, width=BAR_W, height=BAR_H + 6, bg=CARD, highlightthickness=0)
        self.bar.grid(row=1, column=0, columnspan=2, sticky="w")
        self.columnconfigure(0, weight=1)
        self.set()

    def set(self, score=None, threshold=None):
        s = self._get_widget_scaling()
        w, h = BAR_W * s, BAR_H * s
        self.bar.configure(width=w, height=h + 6 * s)
        self.bar.delete("all")
        self.bar.create_rectangle(0, 3 * s, w, 3 * s + h, fill="#2b3342", width=0)
        if score is None:
            self.value.configure(text="–", text_color=MUTED)
            return
        fake = score > threshold
        color = "#e05a50" if fake else "#4caf7a"
        self.bar.create_rectangle(0, 3 * s, max(2, w * score), 3 * s + h, fill=color, width=0)
        x = min(w - 2, w * threshold)
        self.bar.create_line(x, 0, x, h + 6 * s, fill="white", width=2 * s)
        self.value.configure(text=f"{score:.2f}  →  {'sahte' if fake else 'gerçek'}", text_color=color)


class App(ctk.CTk):
    def __init__(self, first=None):
        super().__init__(fg_color=BG)
        self.title("Deepfake Güvenilirlik Kontrolü")
        self.geometry("1040x720")
        self.minsize(1040, 720)
        self.models = self.thr = None
        self.pending = first

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=24, pady=(18, 10))
        ctk.CTkLabel(head, text="Deepfake Güvenilirlik Kontrolü", font=("Segoe UI", 24, "bold")).pack(anchor="w")
        ctk.CTkLabel(head, text="Sosyal medyada yeniden sıkıştırılan görseller için  •  YZM365 Adli Bilişim",
                     text_color=MUTED, font=("Segoe UI", 13)).pack(anchor="w")

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=24, pady=(0, 10))

        left = ctk.CTkFrame(body, fg_color=CARD, corner_radius=14, width=544)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        buttons = ctk.CTkFrame(left, fg_color="transparent")
        buttons.pack(side="bottom", fill="x", padx=16, pady=16)
        self.button = ctk.CTkButton(buttons, text="Modeller yükleniyor…", state="disabled", height=42,
                                    font=("Segoe UI", 14, "bold"), command=self.choose)
        self.button.pack(side="left", fill="x", expand=True)
        self.report_button = ctk.CTkButton(buttons, text="Adli Rapor (PDF)", state="disabled", height=42, width=170,
                                           font=("Segoe UI", 14, "bold"), fg_color="#3d4759",
                                           hover_color="#4a5670", command=self.save_report)
        self.report_button.pack(side="left", padx=(10, 0))
        self.info = ctk.CTkLabel(left, text="", text_color=MUTED, font=("Segoe UI", 12), wraplength=500)
        self.info.pack(side="bottom", padx=16)
        self.preview_holder = ctk.CTkFrame(left, fg_color="transparent")
        self.preview_holder.pack(fill="both", expand=True, padx=16, pady=(16, 6))
        self.preview = None

        right = ctk.CTkFrame(body, fg_color="transparent")
        right.pack(side="left", fill="both", expand=True, padx=(16, 0))
        self.banner = ctk.CTkFrame(right, corner_radius=14, height=110)
        self.banner.pack(fill="x")
        self.banner.pack_propagate(False)
        self.title_label = ctk.CTkLabel(self.banner, text="", font=("Segoe UI", 21, "bold"), text_color="white")
        self.title_label.pack(pady=(28, 2))
        self.sub_label = ctk.CTkLabel(self.banner, text="", font=("Segoe UI", 13), text_color="white")
        self.sub_label.pack()

        card = ctk.CTkFrame(right, fg_color=CARD, corner_radius=14)
        card.pack(fill="both", expand=True, pady=(14, 0))
        ctk.CTkLabel(card, text="Model skorları (0 = gerçek, 1 = sahte)", text_color=MUTED,
                     font=("Segoe UI", 12)).pack(anchor="w", padx=18, pady=(14, 4))
        self.rows = {}
        for key, name in NAMES.items():
            self.rows[key] = ScoreRow(card, name)
            self.rows[key].pack(fill="x", padx=18, pady=6)
        ctk.CTkLabel(card, text="Beyaz çizgi: modelin karar eşiği", text_color=MUTED,
                     font=("Segoe UI", 11)).pack(anchor="w", padx=18)
        self.face_title = ctk.CTkLabel(card, text="Modelin baktığı yüz", text_color=MUTED, font=("Segoe UI", 12))
        self.face_title.pack(anchor="w", padx=18, pady=(10, 4))
        self.face_holder = ctk.CTkFrame(card, fg_color="transparent", height=130)
        self.face_holder.pack(anchor="w", padx=18)
        self.face = self.heat = None
        self.current = None  # (dosya yolu, sonuc): rapor icin

        ctk.CTkLabel(self, wraplength=980, justify="left", text_color=MUTED, font=("Segoe UI", 12),
                     text="Sınırlılık: modeller yalnız yüz değiştirme/oynatma için eğitildi; yapay zekâyla üretilmiş görselleri yakalamaz. Celeb-DF "
                          "testinde sahtelerin yaklaşık %40'ı fark edilmedi. Sonuç tek başına "
                          "kanıt olarak kullanılamaz.").pack(anchor="w", padx=24, pady=(0, 14))
        self.verdict("bekle")
        threading.Thread(target=self.load, daemon=True).start()
        self.poll_load()

    def verdict(self, key, text=None):
        color, title, sub = STYLE[key]
        self.banner.configure(fg_color=color)
        self.title_label.configure(text=title)
        self.sub_label.configure(text=text or sub)

    def load(self):
        try:
            from analyze import analyze, load_models
            from reliability import thresholds

            self.analyze_fn, self.thr = analyze, thresholds()
            self.models = load_models()
        except Exception as e:  # arayuzde gosterilir
            self.load_error = str(e)

    def poll_load(self):
        if getattr(self, "load_error", None):
            self.verdict("hata", "Modeller yüklenemedi.")
            self.info.configure(text=self.load_error[:300])
        elif self.models is None:
            self.after(200, self.poll_load)
        else:
            self.button.configure(text="Görsel Seç", state="normal")
            if self.pending:
                self.run(self.pending)

    def choose(self):
        path = filedialog.askopenfilename(title="Görsel seç",
                                          filetypes=[("Görseller", "*.jpg *.jpeg *.png *.webp")])
        if path:
            self.run(path)

    def run(self, path):
        self.button.configure(text="İnceleniyor…", state="disabled")
        self.report_button.configure(state="disabled")
        self.current = None
        self.result = None

        def work():
            try:
                self.result = self.analyze_fn(path, self.models, self.thr)
            except Exception as e:
                self.result = {"hata": str(e)}

        threading.Thread(target=work, daemon=True).start()
        self.poll_result(path)

    def poll_result(self, path):
        if self.result is None:
            self.after(100, lambda: self.poll_result(path))
            return
        self.show(Path(path).name, self.result)
        self.button.configure(text="Başka Görsel Seç", state="normal")
        if "hata" not in self.result:
            self.current = (path, self.result)
            self.report_button.configure(state="normal")

    def save_report(self):
        path, result = self.current
        out = filedialog.asksaveasfilename(title="Adli raporu kaydet", defaultextension=".pdf",
                                           initialfile=f"{Path(path).stem}_rapor.pdf", filetypes=[("PDF", "*.pdf")])
        if not out:
            return
        try:
            from rapor import build

            build(path, result, self.thr, out)
            os.startfile(out)
        except Exception as e:  # ornegin dosya baska programda acik
            self.info.configure(text=f"Rapor kaydedilemedi: {str(e)[:200]}")

    def show(self, name, r):
        # CTkImage degistirirken eski etiketi yok etmek Tk hatalarini onluyor
        for widget in (self.preview, self.face, self.heat):
            if widget is not None:
                widget.destroy()
        self.preview = self.face = self.heat = None
        self.face_title.configure(text="Modelin baktığı yüz")
        if "gorsel" in r:
            self.preview = ctk.CTkLabel(self.preview_holder, text="", image=picture(r["gorsel"], (500, 440)))
            self.preview.pack(expand=True)
        for row in self.rows.values():
            row.set()
        note = name
        source = r.get("kaynak")
        if "hata" in r:
            messages = {"okunamadi": "Dosya okunamadı (jpg, png ya da webp olmalı).",
                        "yuz_yok": "Görselde yüz bulunamadı."}
            self.verdict("hata", messages.get(r["hata"], "Beklenmeyen bir hata oluştu."))
            if r["hata"] not in messages:
                note += f"\n{r['hata'][:200]}"
        else:
            self.verdict(r["karar"])
            for key, row in self.rows.items():
                row.set(r["skorlar"][key], self.thr[key])
            self.face = ctk.CTkLabel(self.face_holder, text="", image=picture(r["yuz"], (120, 120)))
            self.face.pack(side="left")
            if r["harita"] is not None:
                from heatmap import overlay

                self.face_title.configure(text="Modelin baktığı yüz  •  “sahte” dedirten bölge (kaba ipucu, kanıt değil)")
                self.heat = ctk.CTkLabel(self.face_holder, text="",
                                         image=picture(overlay(r["yuz"], r["harita"]), (120, 120)))
                self.heat.pack(side="left", padx=(12, 0))
            if r["platform"]:
                note += f"  •  Dosya {r['platform']} sıkıştırması taşıyor"
        if source and source["yz"]:  # dosyanin beyani model oylarindan once gelir
            self.verdict("yz", f"Dosyanın kendi beyanı: {source['yz']}.")
        self.info.configure(text=note)


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    App(sys.argv[1] if len(sys.argv) > 1 else None).mainloop()
