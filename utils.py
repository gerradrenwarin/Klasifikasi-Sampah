"""Fungsi bantu: memuat manifest, preprocessing gambar, dan membangun tf.data pipeline.

PENTING: preprocessing pelatihan (muat_gambar) dan aplikasi (praproses_pil) harus identik, dan harus sesuai
dengan model pralatih (EfficientNetB0 Keras: masukan piksel 0-255; normalisasi ada DI DALAM model).
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import ImageOps

import config


def muat_manifest():
    return pd.read_csv(config.MANIFEST)


def muat_gambar(path):
    """Jalur pelatihan/evaluasi: berkas -> tensor float32 224x224x3 berskala 0-255."""
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, config.IMG_SIZE)
    return tf.cast(img, tf.float32)


def praproses_pil(img):
    """Jalur aplikasi: gambar PIL -> array (1, 224, 224, 3) berskala 0-255, rotasi EXIF diperbaiki."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    arr = tf.image.resize(np.array(img), config.IMG_SIZE)
    return np.expand_dims(arr.numpy().astype("float32"), 0)


def buat_dataset(df, kelas, training=False, batch_size=config.BATCH_SIZE):
    """Dataset (gambar 0-255 float32, label integer)."""
    idx = {k: i for i, k in enumerate(kelas)}
    paths = df["path"].values
    labels = df["kelas"].map(idx).values.astype("int32")
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(df), seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (muat_gambar(p), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
