"""Deepfake inceleme uygulamasi: yerel sunucu + uygulama penceresi (Microsoft Edge, adres cubugu olmadan).

Calistirma: UYGULAMA.bat cift tikla   (ya da: python src/app.py [gorsel ...])
Sunucu yalniz bu bilgisayardan (127.0.0.1) ve yalniz bu oturumun anahtariyla erisilebilir; gorsel disari gitmez.
"""
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

if sys.stdout is None:  # pythonw: konsol yok
    sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "src" / "web"
PROFILE = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "DeepfakeInceleme"
EDGE = [Path(os.environ.get(v, "")) / "Microsoft/Edge/Application/msedge.exe"
        for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".png": "image/png",
         ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".json": "application/json"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD = 60 * 1024 * 1024
TOKEN = secrets.token_urlsafe(24)


class Engine:
    """Modeller tek, incelemeler sirayla; sonuclar oturum boyunca bellekte."""

    def __init__(self, first):
        self.first = first
        self.state, self.error = "yukleniyor", None
        self.lock = threading.Lock()
        self.results, self.images = {}, {}
        self.windows, self.last_seen = 0, None

    def load(self):
        try:
            import analyze
            from models_info import load_thresholds

            self.mod, self.thr = analyze, load_thresholds()
            self.models = analyze.load_models()
            self.hashes = {m: hashlib.sha256((ROOT / "models" / f"{m}.onnx").read_bytes()).hexdigest()
                           for m in self.thr}
            self.state = "hazir"
        except Exception as e:
            traceback.print_exc()
            self.error = str(e)
            self.state = "hata"

    def run(self, data, name):
        import cv2

        import provenance

        with self.lock:
            r = self.mod.analyze_bytes(data, name, self.models, self.thr)
        key = secrets.token_hex(8)
        pics = {}
        if "gorsel" in r:
            pics["gorsel"] = cv2.imencode(".jpg", r["gorsel"], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            pics["ela"] = cv2.imencode(".png", self.mod.ela(r["gorsel"]))[1].tobytes()
        if "yuz" in r:
            pics["yuz"] = cv2.imencode(".png", r["yuz"])[1].tobytes()
            if r["harita"] is not None:
                pics["harita"] = cv2.imencode(".png", self.mod.overlay(r["yuz"], r["harita"]))[1].tobytes()
        out = {k: v for k, v in r.items() if k not in ("gorsel", "yuz", "harita", "kose")}
        if "kose" in r:
            out["kose"] = [[round(float(v), 1) for v in p] for p in r["kose"]]
        if "gorsel" in r:
            out["gorunen"] = [r["gorsel"].shape[1], r["gorsel"].shape[0]]
        if "kaynak" in r:
            out["kaynak"] = {**r["kaynak"], "metin": provenance.describe(r["kaynak"])}
        out.update(id=key, resimler=sorted(pics), zaman=f"{datetime.now():%d.%m.%Y %H:%M}")
        self.results[key], self.images[key] = out, pics
        return out


def edge_path():
    return next((p for p in EDGE if p.is_file()), None)


def make_pdf(url):
    """Ekrandaki raporun aynisi, Edge'in kendi yazdiricisiyla PDF'e cevrilir."""
    edge = edge_path()
    if edge is None:
        raise RuntimeError("PDF icin Microsoft Edge gerekli")
    folder = Path(tempfile.mkdtemp(prefix="deepfake_pdf_"))
    try:
        out = folder / "rapor.pdf"
        subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
                        f"--user-data-dir={folder / 'profil'}", "--virtual-time-budget=10000",
                        f"--print-to-pdf={out}", url], timeout=60, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not out.is_file():
            raise RuntimeError("Edge PDF uretemedi")
        return out.read_bytes()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def reference(engine):
    """Test karnesi, skor dagilimlari, esikler ve model ozetleri."""
    card = json.loads((ROOT / "results" / "uygulama_karnesi.json").read_text(encoding="utf-8"))
    return {**card, "esik": engine.thr, "ozet": engine.hashes}


def make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def send(self, body, kind="application/json", code=200, extra=()):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def allowed(self, key):
            """Baska site ya da program istekleri reddedilir: dogru adres + oturum anahtari gerekir.

            Anahtar adresin ilk parcasidir. Cerez kullanilmaz: Edge bazi isteklerde gondermiyordu.
            """
            return (self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"
                    and secrets.compare_digest(key.encode(), TOKEN.encode()))

        def handle_request(self, method):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            key, _, path = unquote(url.path)[1:].partition("/")
            path = "/" + path
            if not self.allowed(key):
                self.close_connection = True
                return self.send({"hata": "yetkisiz"}, code=403)
            try:
                if method == "POST":
                    return self.post(path, query)
                return self.get(path, query)
            except (ConnectionError, TimeoutError):
                self.close_connection = True
            except Exception as e:
                traceback.print_exc()
                self.close_connection = True
                self.send({"hata": str(e)[:300]}, code=500)

        def do_GET(self):
            self.handle_request("GET")

        def do_POST(self):
            self.handle_request("POST")

        def post(self, path, query):
            size = int(self.headers.get("Content-Length") or 0)
            if path != "/api/incele" or not 0 < size <= MAX_UPLOAD:
                self.close_connection = True
                return self.send({"hata": "Dosya boş ya da 60 MB'tan büyük."}, code=400)
            data = self.rfile.read(size)
            self.send(engine.run(data, Path((query.get("ad") or ["görsel"])[0]).name))

        def get(self, path, query):
            if path == "/":
                page = (WEB / "index.html").read_text(encoding="utf-8")
                key = (query.get("rapor") or [""])[0]
                if key in engine.results:  # PDF: veri sayfayla birlikte gelir, yazdirma ag istegi beklemez
                    data = json.dumps({"ref": reference(engine), "sonuc": engine.results[key]}, ensure_ascii=False)
                    page = page.replace('<script src="app.js">', "<script>window.VERI=" + data.replace("<", "\\u003c")
                                        + '</script><script src="app.js">')
                return self.send(page.encode("utf-8"), TYPES[".html"])
            if path == "/api/durum":
                return self.send({"durum": engine.state, "hata": engine.error, "ilk": [Path(p).name for p in engine.first],
                                  "ornek": sorted(p.name for p in (ROOT / "demo").glob("*.jp*g"))})
            if path == "/api/referans":
                return self.send(reference(engine))
            if path == "/api/yasam":  # pencere acik kaldikca acik kalan baglanti
                return self.alive()
            parts = path.strip("/").split("/")
            if parts[:2] == ["api", "ilk"] and len(parts) == 3:
                source = Path(engine.first[int(parts[2])])
                return self.send(engine.run(source.read_bytes(), source.name))
            if parts[:2] == ["api", "ornek"] and len(parts) == 3:
                source = ROOT / "demo" / Path(parts[2]).name
                return self.send(engine.run(source.read_bytes(), source.name))
            if parts[:2] == ["api", "sonuc"] and len(parts) == 3:
                return self.send(engine.results[parts[2]])
            if parts[:2] == ["api", "resim"] and len(parts) == 4:
                data = engine.images[parts[2]][parts[3]]
                return self.send(data, "image/jpeg" if parts[3] == "gorsel" else "image/png")
            if parts[:2] == ["api", "pdf"] and len(parts) == 3:
                r = engine.results[parts[2]]
                pdf = make_pdf(f"http://127.0.0.1:{self.server.server_port}/{TOKEN}/?rapor={r['id']}")
                name = quote(f"{Path(r['ad']).stem}_rapor.pdf")
                return self.send(pdf, "application/pdf",
                                 extra=[("Content-Disposition", f"attachment; filename*=UTF-8''{name}")])
            folder = ROOT / "results" / "grafikler" if parts[0] == "grafik" else WEB
            file = folder / Path(parts[-1]).name
            if file.is_file() and file.suffix in TYPES:
                return self.send(file.read_bytes(), TYPES[file.suffix])
            self.send({"hata": "bulunamadi"}, code=404)

        def alive(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            engine.windows += 1
            try:
                while True:
                    self.wfile.write(b": var\n\n")
                    self.wfile.flush()
                    time.sleep(2)
            finally:
                engine.windows -= 1
                engine.last_seen = time.time()

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # varsayilan 5: ayni anda cok istek gelince baglanti reddediliyordu


def main(first):
    engine = Engine([p for p in first if Path(p).suffix.lower() in IMAGE_EXTS and Path(p).is_file()])
    server = Server(("127.0.0.1", 0), make_handler(engine))
    threading.Thread(target=engine.load, daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/{TOKEN}/"
    if os.environ.get("DEEPFAKE_TEST"):  # otomatik deneme: pencere acma, adresi yaz
        print(url, flush=True)
    elif edge_path():
        subprocess.Popen([str(edge_path()), f"--app={url}", f"--user-data-dir={PROFILE}", "--no-first-run",
                          "--no-default-browser-check", "--disable-sync", "--window-size=1440,900"])
    else:
        webbrowser.open(url)
    started = time.time()
    while True:  # son pencere kapaninca (yenilemeye pay birakarak) cik
        time.sleep(1)
        if engine.windows <= 0 and time.time() - (engine.last_seen or started + 60) > 6:
            return


def show_error(message):
    import ctypes

    ctypes.windll.user32.MessageBoxW(None, message, "Deepfake İnceleme açılamadı", 0x10)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as e:
        show_error(f"{type(e).__name__}: {e}")
        raise
