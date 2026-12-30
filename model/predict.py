import json
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

FOLDER = Path(__file__).parent
model = tf.keras.models.load_model(FOLDER / "emnist_cnn.keras")
LABELS = json.loads((FOLDER / "labels.json").read_text())


def praproses(img):
    # img: gambar PIL, goresan PUTIH di latar HITAM, satu karakter
    img = img.convert("L")
    box = img.getbbox()
    if box is None:
        return None
    img = img.crop(box)
    sisi = max(img.size)
    pad = max(1, sisi // 12)
    kotak = Image.new("L", (sisi + 2 * pad, sisi + 2 * pad), 0)
    kotak.paste(img, ((kotak.width - img.width) // 2, (kotak.height - img.height) // 2))
    a = np.array(kotak.resize((28, 28), Image.BICUBIC), dtype="float32")
    return (a / max(a.max(), 1)).reshape(1, 28, 28, 1)


def tebak(img, n=3):
    # hasil: [(karakter, keyakinan 0..1), ...]
    x = praproses(img)
    if x is None:
        return []
    p = model.predict(x, verbose=0)[0]
    return [(LABELS[i], float(p[i])) for i in p.argsort()[::-1][:n]]


if __name__ == "__main__":
    import sys
    print(tebak(Image.open(sys.argv[1])))
