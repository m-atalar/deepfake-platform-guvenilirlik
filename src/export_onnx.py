"""Modelleri uygulamanin kullandigi ONNX bicimine cevirir (uygulama torch yuklemeden calissin diye).

Cikti: models/<ad>.onnx  -> "logits" (N x 2) ve "feat" (son ozellik haritasi, bolge haritasi icin)
       models/<ad>_cam.npy -> siniflandirici agirlik farki (sahte - gercek)
Kullanim:  python src/export_onnx.py
"""
import numpy as np
import torch
from torch.onnx._internal import onnx_proto_utils

from detector import ROOT, load_model
from models_info import MODELS


class _Wrapped(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.is_xception = hasattr(model, "last_linear")

    def forward(self, x):
        feat = self.model.features(x)
        out = self.model.classifier(feat.clone())
        out = out[0] if isinstance(out, tuple) else out
        return out, torch.relu(feat) if self.is_xception else feat


def main():
    # torch bu adimda "onnx" paketini yalniz ozel islev eklemek icin ister; bizde ozel islev yok
    onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes
    for name in MODELS:
        model = load_model(name, device="cpu")
        if hasattr(model, "efficientnet"):
            model.efficientnet.set_swish(memory_efficient=False)
        head = model.last_linear if hasattr(model, "last_linear") else model.last_layer
        np.save(ROOT / "models" / f"{name}_cam.npy", (head.weight[1] - head.weight[0]).detach().numpy())
        torch.onnx.export(_Wrapped(model).eval(), torch.zeros(1, 3, 256, 256), str(ROOT / "models" / f"{name}.onnx"),
                          input_names=["x"], output_names=["logits", "feat"], opset_version=13, dynamo=False)
        print("yazildi:", name)


if __name__ == "__main__":
    main()
