"""Grad-CAM: menunjukkan bagian gambar yang paling memengaruhi keputusan model.

Struktur model (lihat train.py): input -> augmentasi -> EfficientNetB0 (bersarang) -> GAP -> Dropout -> Dense.
Karena backbone bersarang, gradien dihitung terhadap keluaran backbone (peta fitur 7x7x1280),
lalu lapisan setelahnya dijalankan ulang secara manual.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras


def _cari_backbone(model):
    for lap in model.layers:
        if isinstance(lap, keras.Model) and lap.name.startswith("efficientnet"):
            return lap
    for lap in model.layers:                       # cadangan: model bersarang apa pun selain augmentasi
        if isinstance(lap, keras.Model) and lap.name != "augmentasi":
            return lap
    raise ValueError("Backbone tidak ditemukan di dalam model.")


def hitung_gradcam(model, x, indeks_kelas=None):
    """x: array (1, 224, 224, 3) skala 0-255. Mengembalikan heatmap (h, w) bernilai 0-1."""
    backbone = _cari_backbone(model)
    kepala = model.layers[model.layers.index(backbone) + 1:]
    x = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        fitur = backbone(x, training=False)
        tape.watch(fitur)
        h = fitur
        for lap in kepala:
            h = lap(h)
        if indeks_kelas is None:
            indeks_kelas = int(tf.argmax(h[0]))
        skor = h[:, indeks_kelas]
    grad = tape.gradient(skor, fitur)
    bobot = tf.reduce_mean(grad, axis=(1, 2))                       # (1, kanal)
    cam = tf.reduce_sum(fitur * bobot[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam).numpy()
    return cam / (cam.max() + 1e-8)
