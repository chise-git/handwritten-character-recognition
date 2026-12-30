"""Buat docs/index.html dari folder model hasil ekstrak model_emnist.zip.

Pakai:  python build.py <folder_berisi_emnist_cnn.keras_dan_labels.json>
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).parent
src = Path(sys.argv[1])
model = tf.keras.models.load_model(src / "emnist_cnn.keras")
labels = json.loads((src / "labels.json").read_text())

layers, blobs, conv = [], [], None
for layer in model.layers:
    kind = type(layer).__name__
    if kind == "Conv2D":
        conv = layer.get_weights()[0]
    elif kind == "BatchNormalization":
        # lebur batchnorm ke dalam konvolusi sebelumnya
        gamma, beta, mean, var = layer.get_weights()
        scale = gamma / np.sqrt(var + layer.epsilon)
        layers.append({"type": "conv", "in": conv.shape[2], "out": conv.shape[3]})
        blobs += [conv * scale, beta - mean * scale]
    elif kind == "MaxPooling2D":
        layers.append({"type": "pool"})
    elif kind == "Dense":
        w, b = layer.get_weights()
        layers.append({"type": "dense", "in": w.shape[0], "out": w.shape[1],
                       "relu": layer.activation.__name__ == "relu"})
        blobs += [w, b]

raw = np.concatenate([a.ravel() for a in blobs]).astype("<f2").tobytes()
data = {"labels": labels, "layers": layers, "weights": base64.b64encode(raw).decode()}
html = (ROOT / "template.html").read_text(encoding="utf-8")
html = html.replace("/*MODEL*/", "const MODEL=" + json.dumps(data, separators=(",", ":")) + ";")
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "index.html").write_text(html, encoding="utf-8")
print(f"docs/index.html: {len(html) / 1e6:.1f} MB")
