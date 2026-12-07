import csv
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers

KELAS = 6
OUT = Path("hasil")
OUT.mkdir(exist_ok=True)

# weights=None cukup: jumlah parameter sama dengan weights="imagenet"
base = tf.keras.applications.EfficientNetB0(
    include_top=False, weights=None, input_shape=(224, 224, 3))
base.trainable = False   # dibekukan pada tahap 1

augmentasi = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="augmentasi")

inp = layers.Input((224, 224, 3))
x = augmentasi(inp)
x = base(x)
gap = layers.GlobalAveragePooling2D()
x = gap(x)
drop = layers.Dropout(0.3)
x = drop(x)
dense = layers.Dense(KELAS, activation="softmax")
out = dense(x)
model = tf.keras.Model(inp, out)

def shape(t):
    return "(" + ", ".join(str(d) for d in t.shape[1:]) + ")"

baris = [
    ("Input", shape(inp), 0, "Piksel 0-255"),
    ("Augmentasi (4 lapisan)", shape(inp), 0, "Aktif hanya saat pelatihan"),
    ("EfficientNetB0 (tanpa kepala)", shape(base.output), base.count_params(),
     "Bobot ImageNet; dibekukan pada tahap 1"),
    ("Global average pooling", shape(gap.output), 0, "Rerata spasial tiap peta fitur"),
    ("Dropout (0,3)", shape(drop.output), 0, "Regularisasi"),
    ("Dense + softmax", shape(dense.output), dense.count_params(),
     f"1280 x {KELAS} + {KELAS} bias; 5 keluaran (6.405) pada baseline"),
]

total = sum(b[2] for b in baris)
terlatih = sum(w.shape.num_elements() for w in model.trainable_weights)
baris.append(("Total", "", total, f"Parameter terlatih tahap 1: {terlatih:,}".replace(",", ".")))

path = OUT / "arsitektur_model.csv"
with open(path, "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["Lapisan", "Bentuk keluaran", "Parameter", "Keterangan"])
    wr.writerows(baris)

print("Tersimpan:", path)
model.summary()