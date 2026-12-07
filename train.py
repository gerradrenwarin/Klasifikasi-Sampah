"""Melatih model klasifikasi sampah.

  python train.py --mode baseline                          # EfficientNetB0, TrashNet saja (5 kelas)
  python train.py --mode full                              # EfficientNetB0, TrashNet + lokal (6 kelas) -> model utama
  python train.py --mode full --arsitektur mobilenetv2     # pembanding: MobileNetV2 (transfer learning)
  python train.py --mode full --arsitektur resnet50v2      # pembanding: ResNet50V2 (transfer learning)
  python train.py --mode full --arsitektur cnn_scratch     # pembanding: CNN sederhana dari nol (tanpa pretrained)

Model pralatih dilatih 2 tahap (kepala klasifikasi, lalu fine-tuning). CNN dari nol dilatih 1 tahap.
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

import config
from utils import buat_dataset, muat_manifest

# (konstruktor, perlu penskalaan manual ke [-1, 1]?)
# EfficientNetB0 di Keras sudah memuat preprocessing sendiri (masukan 0-255).
# MobileNetV2 dan ResNet50V2 mengharapkan masukan di rentang [-1, 1].
PRETRAINED = {
    "efficientnetb0": (keras.applications.EfficientNetB0, False),
    "mobilenetv2": (keras.applications.MobileNetV2, True),
    "resnet50v2": (keras.applications.ResNet50V2, True),
}


def siapkan_data(mode):
    df = muat_manifest()
    if mode == "baseline":
        kelas = config.KELAS_TRASHNET
        df = df[(df.sumber == "trashnet") & df.kelas.isin(kelas)]
    else:
        kelas = config.KELAS
    return df[df.split == "train"], df[df.split == "val"], kelas


def bangun_model(n_kelas, arsitektur="efficientnetb0", dropout=config.DROPOUT):
    augmentasi = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="augmentasi",
    )
    inp = keras.Input(shape=(*config.IMG_SIZE, 3))
    x = augmentasi(inp)

    if arsitektur == "cnn_scratch":
        backbone = None
        x = layers.Rescaling(1.0 / 255)(x)
        for filt in (32, 64, 128, 256):
            x = layers.Conv2D(filt, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x)   # momentum rendah: statistik BN cepat menyesuaikan (stabil saat evaluasi)
            x = layers.ReLU()(x)
            x = layers.MaxPooling2D()(x)
    else:
        konstruktor, perlu_skala = PRETRAINED[arsitektur]
        backbone = konstruktor(include_top=False, weights="imagenet", input_shape=(*config.IMG_SIZE, 3))
        backbone.trainable = False
        if perlu_skala:
            x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
        x = backbone(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_kelas, activation="softmax", name="klasifikasi")(x)
    return keras.Model(inp, out, name=f"{arsitektur}_sampah"), backbone


def kompilasi(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def callbacks(path_model, sabar=5):
    return [
        keras.callbacks.ModelCheckpoint(path_model, monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=sabar, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
    ]


def gabung(h1, h2):
    if h2 is None:
        return {k: list(v) for k, v in h1.history.items()}
    return {k: list(h1.history[k]) + list(h2.history[k]) for k in h1.history}


def plot_kurva(hist, batas_tahap, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, (k, judul) in zip(ax, [("accuracy", "Akurasi"), ("loss", "Loss")]):
        a.plot(hist[k], label="train")
        a.plot(hist["val_" + k], label="validasi")
        if batas_tahap > 0:
            a.axvline(batas_tahap - 0.5, color="gray", linestyle="--", label="mulai fine-tuning")
        a.set_title(judul)
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def simpan_json(obj, path):
    """Tulis JSON; nilai NumPy/TensorFlow diubah ke tipe Python biasa."""
    def ubah(o):
        return o.item() if hasattr(o, "item") else str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=ubah)


def laporan_trainable(model, backbone, tahap):
    """Bukti perlakuan beku/buka: jumlah parameter terlatih dan jumlah lapisan BatchNorm yang masih terlatih."""
    n_latih = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    n_bn = 0
    if backbone is not None:
        n_bn = sum(1 for lap in backbone.layers if isinstance(lap, layers.BatchNormalization) and lap.trainable)
    print(f"[{tahap}] parameter terlatih: {n_latih:,} dari {model.count_params():,} | BatchNorm terlatih: {n_bn}")
    return {"parameter_terlatih": n_latih, "batchnorm_terlatih": n_bn}


def diagnosis_overfitting(model, ds_train, ds_val, hist):
    """Akurasi latih dihitung TANPA augmentasi/dropout (mode inferensi) agar adil dibanding validasi."""
    acc_tr = float(model.evaluate(ds_train, verbose=0)[1])
    acc_va = float(model.evaluate(ds_val, verbose=0)[1])
    gap = acc_tr - acc_va
    vl, tl = hist["val_loss"], hist["loss"]
    ep_best = int(np.argmin(vl))
    val_naik = vl[-1] > min(vl) * 1.05 and tl[-1] < tl[ep_best]      # val_loss naik saat train loss turun
    if gap >= config.GAP_OVERFIT_TINGGI:
        level = "TINGGI"
    elif gap >= config.GAP_OVERFIT_SEDANG or val_naik:
        level = "SEDANG"
    else:
        level = "RENDAH"
    saran = []
    if level != "RENDAH":
        saran = ["tambah foto lokal / data kelas lemah", "naikkan --dropout (mis. 0.4-0.5)",
                 "kurangi --unfreeze (buka lebih sedikit lapisan)", "perkuat augmentasi", "turunkan LR fine-tuning"]
    d = {"akurasi_latih_bersih": round(acc_tr, 4), "akurasi_validasi": round(acc_va, 4), "selisih": round(gap, 4),
         "epoch_val_loss_terbaik": ep_best + 1, "total_epoch": len(vl), "val_loss_naik_saat_train_turun": bool(val_naik),
         "tingkat_overfitting": level, "saran": saran}
    print(f"Diagnosis overfitting: latih(bersih)={acc_tr:.3f} validasi={acc_va:.3f} selisih={gap:.3f} -> {level}")
    for t in saran:
        print("   saran:", t)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "full"], default="full")
    ap.add_argument("--arsitektur", choices=config.ARSITEKTUR, default="efficientnetb0")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--dropout", type=float, default=config.DROPOUT)
    ap.add_argument("--epoch", type=int, default=None, help="khusus CNN dari nol: jumlah epoch (mis. 3 untuk uji cepat)")
    ap.add_argument("--unfreeze", type=int, default=config.UNFREEZE_LAYERS, help="jumlah lapisan terakhir backbone yang dibuka")
    a = ap.parse_args()
    nama = config.nama_model(a.mode, a.arsitektur, a.seed)

    keras.utils.set_random_seed(a.seed)
    config.MODEL_DIR.mkdir(exist_ok=True)
    config.HASIL_DIR.mkdir(exist_ok=True)

    df_train, df_val, kelas = siapkan_data(a.mode)
    print(f"[{nama}] {len(df_train)} train, {len(df_val)} val, kelas = {kelas}")

    ds_train = buat_dataset(df_train, kelas, training=True)
    ds_val = buat_dataset(df_val, kelas)

    # bobot kelas untuk menangani ketidakseimbangan (mis. 'residu' di TrashNet hanya 137 foto)
    y = df_train.kelas.map({k: i for i, k in enumerate(kelas)}).values
    bobot = compute_class_weight("balanced", classes=np.arange(len(kelas)), y=y)
    bobot = {i: float(w) for i, w in enumerate(bobot)}
    print("Bobot kelas:", {kelas[i]: round(w, 2) for i, w in bobot.items()})

    model, backbone = bangun_model(len(kelas), a.arsitektur, a.dropout)
    jejak = {}
    path_model = str(config.MODEL_DIR / f"{nama}.keras")
    mulai = time.time()

    if backbone is None:
        # CNN dari nol: satu tahap, semua bobot dilatih dari awal
        kompilasi(model, config.LR_HEAD)
        jejak["tahap1"] = laporan_trainable(model, backbone, "CNN dari nol")
        h1 = model.fit(ds_train, validation_data=ds_val, epochs=a.epoch or (config.EPOCH_HEAD + config.EPOCH_FINE),
                       class_weight=bobot, callbacks=callbacks(path_model, sabar=10))
        h2, tahap1 = None, 0
    else:
        # Tahap 1: latih kepala klasifikasi saja
        kompilasi(model, config.LR_HEAD)
        jejak["tahap1"] = laporan_trainable(model, backbone, "tahap 1: backbone beku")
        h1 = model.fit(ds_train, validation_data=ds_val, epochs=config.EPOCH_HEAD,
                       class_weight=bobot, callbacks=callbacks(path_model))
        # Tahap 2: buka sebagian lapisan atas backbone (BatchNorm tetap beku), learning rate kecil
        backbone.trainable = True
        batas = max(len(backbone.layers) - a.unfreeze, 0)
        for lap in backbone.layers[:batas]:
            lap.trainable = False
        for lap in backbone.layers:
            if isinstance(lap, layers.BatchNormalization):
                lap.trainable = False
        kompilasi(model, config.LR_FINE)
        jejak["tahap2"] = laporan_trainable(model, backbone, "tahap 2: fine-tuning")
        assert jejak["tahap2"]["batchnorm_terlatih"] == 0, "BatchNorm seharusnya tetap beku"
        h2 = model.fit(ds_train, validation_data=ds_val, epochs=config.EPOCH_FINE,
                       class_weight=bobot, callbacks=callbacks(path_model))
        tahap1 = len(h1.history["loss"])

    durasi = time.time() - mulai
    hist = {k: [float(x) for x in v] for k, v in gabung(h1, h2).items()}   # pastikan float biasa (aman untuk JSON)

    # 1) simpan dulu semua yang terpenting, SEBELUM diagnosis, agar tidak hilang bila ada galat belakangan
    model.save(path_model)
    with open(config.MODEL_DIR / f"{nama}_kelas.json", "w") as f:
        json.dump(kelas, f)
    info = {"history": hist, "durasi_detik": durasi, "n_train": len(df_train), "n_val": len(df_val),
            "tahap1_epoch": tahap1, "parameter": int(model.count_params()), "seed": a.seed,
            "dropout": a.dropout, "unfreeze": a.unfreeze, "trainable": jejak}
    path_hist = config.HASIL_DIR / f"{nama}_history.json"
    simpan_json(info, path_hist)
    try:
        plot_kurva(hist, tahap1, config.HASIL_DIR / f"{nama}_kurva_training.png")
    except Exception as e:
        print(f"[peringatan] kurva training gagal dibuat: {e!r}")
    print(f"Tersimpan: {path_model}, {config.MODEL_DIR / (nama + '_kelas.json')}, {path_hist}, "
          f"{config.HASIL_DIR / (nama + '_kurva_training.png')}")

    # 2) diagnosis overfitting (tambahan); kegagalannya tidak boleh membatalkan hasil di atas
    try:
        info["diagnosis"] = diagnosis_overfitting(model, buat_dataset(df_train, kelas), ds_val, hist)
        simpan_json(info, path_hist)
    except Exception as e:
        print(f"[peringatan] diagnosis overfitting gagal: {e!r}")
    print(f"Selesai dalam {durasi/60:.1f} menit. Model: {path_model}")


if __name__ == "__main__":
    main()