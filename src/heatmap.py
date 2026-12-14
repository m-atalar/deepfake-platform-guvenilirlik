"""Sinif etkinlesme haritasi (CAM): modelin "sahte" kararini yuzun hangi bolgesinden cikardigi.

Uc modelin de sonu "ortalama havuzlama + tek dogrusal katman" oldugu icin harita yaklasik degil,
skorun bolgelere tam dagilimidir. Harita modelin BAKTIGI yeri gosterir; o bolgenin
degistirildigini kanitlamaz.
"""
import cv2
import numpy as np
import torch

from faces import RES


@torch.inference_mode()
def cam(model, crops, device="cuda"):
    """crops: [BGR 256x256] -> (sahte olasiliklari, haritalar N x 256 x 256, >= 0)."""
    rgb = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops])
    x = torch.from_numpy((rgb.astype(np.float32) / 255 - 0.5) / 0.5).permute(0, 3, 1, 2).to(device)
    feat = model.features(x)
    if hasattr(model, "last_linear"):  # Xception: siniflandiricidan once ReLU
        feat = torch.relu(feat)
        weight = model.last_linear.weight
    else:  # EfficientNet-B4
        weight = model.last_layer.weight
    out = model.classifier(feat.clone())
    out = out[0] if isinstance(out, tuple) else out
    probs = torch.softmax(out, 1)[:, 1]
    maps = torch.relu(torch.einsum("c,nchw->nhw", weight[1] - weight[0], feat))
    maps = torch.nn.functional.interpolate(maps[:, None], (RES, RES), mode="bilinear", align_corners=False)[:, 0]
    return probs.cpu().tolist(), maps.cpu().numpy()


def overlay(crop, heat):
    """Yuz kirpigi + harita -> BGR renkli gosterim. Harita kendi en buyugune gore olceklenir."""
    h = heat / heat.max() if heat.max() > 0 else heat
    color = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (0.6 * h)[..., None]
    return (crop * (1 - alpha) + color * alpha).astype(np.uint8)
