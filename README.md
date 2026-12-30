# Handwritten Character Recognition

CNN (TensorFlow/Keras, dataset EMNIST) yang mengenali satu huruf atau angka tulisan tangan.

**Cara mencoba:** unduh `docs/index.html`, lalu buka di browser.

Model berjalan di browser, jadi gambar tidak dikirim ke server. Mengenali 47 kelas: 0–9, A–Z, dan a b d e f g h n q r t.

## Isi repo

| Path | Isi |
| --- | --- |
| `model/` | Model Keras, daftar label, dan `predict.py` |
| `template.html` | Tampilan web dan mesin inferensi JavaScript |
| `build.py` | Menanam bobot model ke `template.html` |
| `docs/` | Hasil build: web demo dalam satu file |

## Membangun ulang

```
pip install -r model/requirements.txt "numpy<2.4"
python build.py model
```
# testing web
https://handwritten-character-recognition-23456789.streamlit.app/
