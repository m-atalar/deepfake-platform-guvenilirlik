"""H3: Xception'a kisa ek egitim (FF++ egitim bolumu, gercek + Deepfakes).

Iki kol, ayni ayarlarla:
  clean  yalnizca temiz kareler (kontrol)
  aug    her ornek icin rastgele: temiz / WhatsApp benzeri / Telegram benzeri / rastgele sikistirma
Epoch secimi ve esik yalnizca dogrulama bolumuyle yapilir; testset hic kullanilmaz.
Cikti: models/xception_ft_{clean,aug}_best.pth, results/h3_dogrulama.csv

python src/train.py 4yontem : dort FF++ yontemiyle egitim (dengeli ornekleme)
  -> models/xception_ft4_{clean,aug}_best.pth, results/h3b_dogrulama.csv
"""
import csv
import random
import sys
import time

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from awake import keep_awake
from detector import load_model
from faces import ROOT

EPOCHS = 5
BATCH = 16
LR = 2e-5
SEED = 42
KINDS = ("clean", "wa", "tg", "rnd")
EVAL_KINDS = ("clean", "wa", "tg")


FOUR = sys.argv[1:] == ["4yontem"]
FAKES = ("fake", "Face2Face", "FaceSwap", "NeuralTextures") if FOUR else ("fake",)
RUN, LOG = ("ft4", "h3b_dogrulama.csv") if FOUR else ("ft", "h3_dogrulama.csv")


def frames(split):
    """-> [(kirpik yolunun tur eki oncesi kismi, etiket)]"""
    out = []
    for label, name in ((0, "real"), *((1, f) for f in FAKES)):
        for p in sorted((ROOT / "data_crops" / split / name).glob("*/*_clean.png")):
            out.append((str(p)[: -len("clean.png")], label))
    return out


class Crops(Dataset):
    def __init__(self, items, kinds, train=False):
        self.items, self.kinds, self.train = items, kinds, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        stem, label = self.items[i]
        kind = random.choice(self.kinds)
        bgr = cv2.imdecode(np.fromfile(f"{stem}{kind}.png", np.uint8), cv2.IMREAD_COLOR)
        if self.train and random.random() < 0.5:
            bgr = bgr[:, ::-1]
        rgb = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255 - 0.5) / 0.5
        return torch.from_numpy(x).permute(2, 0, 1), label


def forward(model, x):
    out = model.classifier(model.features(x))
    return out[0] if isinstance(out, tuple) else out


@torch.inference_mode()
def validate(model, loaders):
    """-> ({tur: AUC}, dengeli dogrulugu en yuksek yapan esik)"""
    model.eval()
    aucs, ys, ps = {}, [], []
    for kind, loader in loaders.items():
        y, p = [], []
        for x, label in loader:
            p += torch.softmax(forward(model, x.cuda()), 1)[:, 1].cpu().tolist()
            y += label.tolist()
        aucs[kind] = roc_auc_score(y, p)
        ys += y
        ps += p
    fpr, tpr, thr = roc_curve(ys, ps)
    return aucs, float(thr[np.argmax(tpr - fpr)])


def main():
    keep_awake()
    train, val = frames("train"), frames("val")
    print(f"egitim kare={len(train)} dogrulama kare={len(val)}", flush=True)
    loaders = {k: DataLoader(Crops(val, (k,)), batch_size=32, num_workers=2, persistent_workers=True)
               for k in EVAL_KINDS}
    rows = []

    def log(arm, epoch, aucs, thr, loss=""):
        mean = sum(aucs.values()) / len(aucs)
        rows.append([arm, epoch, loss, *(round(aucs[k], 5) for k in EVAL_KINDS), round(mean, 5), round(thr, 5)])
        with open(ROOT / "results" / LOG, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["kol", "epoch", "kayip", *(f"auc_{k}" for k in EVAL_KINDS), "auc_ort", "esik"])
            w.writerows(rows)
        print(f"{arm} epoch={epoch} kayip={loss} " + " ".join(f"{k}={v:.4f}" for k, v in aucs.items())
              + f" esik={thr:.3f}", flush=True)
        return mean

    log("hazir", 0, *validate(load_model(), loaders))
    for arm, kinds in (("clean", ("clean",)), ("aug", KINDS)):
        random.seed(SEED)
        torch.manual_seed(SEED)
        model = load_model()
        opt = torch.optim.Adam(model.parameters(), LR, weight_decay=5e-4)
        scaler = torch.amp.GradScaler()
        # her turda yarisi gercek, yarisi sahte; dort yontemli egitimde yontemler sahte yari icinde esit
        counts = np.bincount([label for _, label in train])
        weights = [1.0 / counts[label] for _, label in train]
        sampler = WeightedRandomSampler(weights, len(FAKES) * int(counts[0])) if FOUR else None
        loader = DataLoader(Crops(train, kinds, train=True), batch_size=BATCH, sampler=sampler, shuffle=sampler is None,
                            num_workers=6, drop_last=True, persistent_workers=True)
        best = 0
        for epoch in range(1, EPOCHS + 1):
            model.train()
            start, total = time.time(), 0.0
            for x, y in loader:
                opt.zero_grad()
                with torch.autocast("cuda"):
                    loss = torch.nn.functional.cross_entropy(forward(model, x.cuda()), y.cuda())
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item()
            aucs, thr = validate(model, loaders)
            score = log(arm, epoch, aucs, thr, round(total / len(loader), 4))
            print(f"  sure {time.time() - start:.0f} sn", flush=True)
            if score > best:
                best = score
                torch.save(model.state_dict(), ROOT / "models" / f"xception_{RUN}_{arm}_best.pth")


if __name__ == "__main__":
    main()
