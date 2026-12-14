"""DeepfakeBench Xception / EfficientNet-B4 agirliklarini (FF++ c23 ile egitilmis) yukler, skor uretir."""
import importlib.util
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def _load_xception_class():
    # networks/xception.py yalnizca kayit dekoratoru icin metrics.registry ister; bos karsiligini veriyoruz
    class _Registry:
        def register_module(self, module_name=None):
            return lambda cls: cls

    pkg, reg = types.ModuleType("metrics"), types.ModuleType("metrics.registry")
    reg.BACKBONE = _Registry()
    pkg.registry = reg
    sys.modules.setdefault("metrics", pkg)
    sys.modules.setdefault("metrics.registry", reg)
    path = ROOT / "third_party" / "DeepfakeBench" / "training" / "networks" / "xception.py"
    spec = importlib.util.spec_from_file_location("dfb_xception", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Xception


class _EffNetB4(torch.nn.Module):
    """DeepfakeBench networks/efficientnetb4.py ile ayni katman adlari."""

    def __init__(self):
        super().__init__()
        from efficientnet_pytorch import EfficientNet

        self.efficientnet = EfficientNet.from_name("efficientnet-b4")
        self.efficientnet._conv_stem = torch.nn.Conv2d(3, 48, kernel_size=3, stride=2, bias=False)
        self.efficientnet._fc = torch.nn.Identity()
        self.last_layer = torch.nn.Linear(1792, 2)

    def features(self, x):
        return self.efficientnet.extract_features(x)

    def classifier(self, x):
        return self.last_layer(x.mean(dim=(2, 3)))


def load_model(name="xception", device="cuda"):
    """name: "xception", "effnb4" ya da ek egitimli "xception_ft_clean" / "xception_ft_aug"."""
    if name.startswith("xception"):
        model = _load_xception_class()({"mode": "original", "num_classes": 2, "inc": 3, "dropout": False})
    elif name == "effnb4":
        model = _EffNetB4()
    else:
        raise ValueError(f"bilinmeyen model: {name}")
    weights = ROOT / "models" / f"{name}_best.pth"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def predict(model, image_paths, batch=32, device="cuda"):
    """Kirpilmis yuz dosyalari -> her biri icin sahte olma olasiligi."""
    probs = []
    for i in range(0, len(image_paths), batch):
        imgs = []
        for p in image_paths[i:i + batch]:
            bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB)
            imgs.append((rgb.astype(np.float32) / 255 - 0.5) / 0.5)
        x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device)
        logits, _ = _forward(model, x)
        probs += torch.softmax(logits, 1)[:, 1].cpu().tolist()
    return probs


def _forward(model, x):
    feat = model.features(x)
    out = model.classifier(feat)
    return (out if isinstance(out, tuple) else (out, feat))
