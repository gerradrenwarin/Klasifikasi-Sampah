"""Pencatatan hasil training dan evaluasi ke folder hasil/.

Dipanggil otomatis oleh train.py dan evaluate.py. File yang dihasilkan:

  hasil/<mode>_log_epoch.csv            metrik tiap epoch (tahap 1 & 2)
  hasil/<mode>_ringkasan_training.json  ringkasan satu run training
  hasil/riwayat_training.csv            SEMUA run training (ditambah di baris baru, tidak ditimpa)
  hasil/riwayat_evaluasi.csv            SEMUA hasil evaluasi data uji (ditambah di baris baru)
"""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import config


# Batas praktis (bukan standar baku) - harus sama dengan Bab 2 subbab 2.2.10 di laporan
BATAS_RINGAN = 0.05      # selisih akurasi latih - validasi (poin 0-1): >= ini = overfitting ringan
BATAS_OVERFIT = 0.10     # > ini = overfitting


def nilai_overfitting(selisih):
    if selisih > BATAS_OVERFIT:
        return "overfitting"
    if selisih >= BATAS_RINGAN:
        return "ringan"
    return "tidak ada indikasi"


def epoch_terpilih(val_loss, n_tahap1):
    """Indeks epoch (0-based) yang bobotnya disimpan: val_loss terendah pada tahap 2
    (EarlyStopping restore_best_weights). Jika tahap 2 kosong, pakai seluruh epoch."""
    n = len(val_loss)
    rentang = range(n_tahap1, n) if n > n_tahap1 else range(n)
    return min(rentang, key=lambda i: val_loss[i])


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def _tambah_baris(path, baris):
    """Tambah satu baris ke CSV; tulis header bila file baru."""
    path = Path(path)
    baru = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris.keys()))
        if baru:
            w.writeheader()
        w.writerow(baris)


def catat_training(mode, kelas, hist, n_epoch_tahap1, durasi_detik, n_train, n_val,
                   path_model, versi_tf=""):
    """Catat hasil training untuk model yang disimpan (models/<mode>.keras)."""
    config.HASIL_DIR.mkdir(exist_ok=True)
    n_epoch = len(hist["loss"])

    # log per epoch
    kunci = list(hist.keys())
    with open(config.HASIL_DIR / f"{mode}_log_epoch.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "tahap"] + kunci)
        for i in range(n_epoch):
            w.writerow([i + 1, 1 if i < n_epoch_tahap1 else 2] + [round(float(hist[k][i]), 6) for k in kunci])

    terpilih = epoch_terpilih(hist["val_loss"], n_epoch_tahap1)

    selisih = float(hist["accuracy"][terpilih]) - float(hist["val_accuracy"][terpilih])
    ringkasan = {
        "waktu": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "arsitektur": "EfficientNetB0 (transfer learning 2 tahap)",
        "kelas": kelas,
        "n_train": int(n_train),
        "n_val": int(n_val),
        "epoch_tahap1_jalan": int(n_epoch_tahap1),
        "epoch_tahap2_jalan": int(n_epoch - n_epoch_tahap1),
        "epoch_terpilih": int(terpilih + 1),
        "train_acc": round(float(hist["accuracy"][terpilih]), 4),
        "val_acc": round(float(hist["val_accuracy"][terpilih]), 4),
        "train_loss": round(float(hist["loss"][terpilih]), 4),
        "val_loss": round(float(hist["val_loss"][terpilih]), 4),
        "selisih_acc_latih_val": round(selisih, 4),
        "status_overfitting": nilai_overfitting(selisih),
        "val_loss_terakhir_minus_terbaik": round(float(hist["val_loss"][-1] - hist["val_loss"][terpilih]), 4),
        "val_acc_tertinggi": round(float(max(hist["val_accuracy"])), 4),
        "durasi_menit": round(durasi_detik / 60, 2),
        "hiperparameter": {
            "img_size": list(config.IMG_SIZE), "batch_size": config.BATCH_SIZE,
            "epoch_head_maks": config.EPOCH_HEAD, "epoch_fine_maks": config.EPOCH_FINE,
            "lr_head": config.LR_HEAD, "lr_fine": config.LR_FINE,
            "unfreeze_layers": config.UNFREEZE_LAYERS, "dropout": config.DROPOUT,
            "seed": config.SEED,
        },
        "versi_tensorflow": versi_tf,
        "file_model": str(path_model),
        "md5_model": _md5(path_model),
    }
    with open(config.HASIL_DIR / f"{mode}_ringkasan_training.json", "w", encoding="utf-8") as f:
        json.dump(ringkasan, f, indent=2, ensure_ascii=False)

    baris = {k: v for k, v in ringkasan.items() if k not in ("kelas", "hiperparameter")}
    baris["kelas"] = ";".join(kelas)
    for k, v in ringkasan["hiperparameter"].items():
        baris[k] = v if not isinstance(v, list) else "x".join(map(str, v))
    _tambah_baris(config.HASIL_DIR / "riwayat_training.csv", baris)
    return ringkasan


def catat_evaluasi(ringkasan, mode, sumber, split, path_model):
    """Tambahkan hasil evaluasi (dari evaluate.py) ke hasil/riwayat_evaluasi.csv."""
    config.HASIL_DIR.mkdir(exist_ok=True)
    baris = {
        "waktu": datetime.now().isoformat(timespec="seconds"),
        "mode": mode, "sumber": sumber, "split": split,
        "tag": ringkasan["tag"], "n": ringkasan["n"],
        "accuracy": ringkasan["accuracy"], "macro_f1": ringkasan["macro_f1"],
        "weighted_f1": ringkasan["weighted_f1"],
        "md5_model": _md5(path_model),
    }
    _tambah_baris(config.HASIL_DIR / "riwayat_evaluasi.csv", baris)
