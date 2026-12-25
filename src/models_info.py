"""Oy birligi kurali: modeller, esikler, karar. (Agir kutuphane yuklemez; uygulama da bunu kullanir.)"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"xception": "", "xception_ft4_aug": "xception_ft4_aug_", "effnb4": "effnb4_"}  # ad -> sonuc dosyasi on eki
THRESHOLDS = ROOT / "results" / "h4_esikler.json"


def load_thresholds():
    return json.loads(THRESHOLDS.read_text(encoding="utf-8"))


def decide(probs, thr):
    votes = {probs[m] > thr[m] for m in MODELS}
    return "emin degilim" if len(votes) > 1 else ("sahte" if votes.pop() else "gercek")
