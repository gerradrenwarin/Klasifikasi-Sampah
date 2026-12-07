"""Konfigurasi bersama untuk seluruh skrip proyek P07 - Klasifikasi Sampah dari Gambar."""
from pathlib import Path

SEED = 42
IMG_SIZE = (224, 224)          # input standar EfficientNetB0
BATCH_SIZE = 32

# 6 kelas proyek (urutan alfabet agar konsisten)
KELAS = ["kaca", "kertas", "logam", "organik", "plastik", "residu"]

# TrashNet tidak punya kelas organik. Folder aslinya dipetakan ke kelas proyek:
#   cardboard + paper -> kertas | glass -> kaca | metal -> logam | plastic -> plastik | trash -> residu
PEMETAAN_TRASHNET = {
    "cardboard": "kertas",
    "paper": "kertas",
    "glass": "kaca",
    "metal": "logam",
    "plastic": "plastik",
    "trash": "residu",
}
KELAS_TRASHNET = ["kaca", "kertas", "logam", "plastik", "residu"]   # 5 kelas yang ada di TrashNet

DATA_DIR = Path("data")
MODEL_DIR = Path("models")
HASIL_DIR = Path("hasil")
MANIFEST = DATA_DIR / "manifest.csv"

RASIO_SPLIT = (0.70, 0.15, 0.15)   # train / val / test

# Hiperparameter pelatihan
EPOCH_HEAD = 10        # tahap 1: backbone dibekukan
EPOCH_FINE = 20        # tahap 2: fine-tuning sebagian lapisan atas
LR_HEAD = 1e-3
LR_FINE = 1e-5
UNFREEZE_LAYERS = 40   # jumlah lapisan terakhir backbone yang dibuka saat fine-tuning
DROPOUT = 0.3


# Arsitektur yang tersedia. 'efficientnetb0' = model utama proyek; lainnya = pembanding.
ARSITEKTUR = ["efficientnetb0", "mobilenetv2", "resnet50v2", "cnn_scratch"]


def nama_model(mode, arsitektur="efficientnetb0", seed=SEED):
    """Nama berkas model. Model utama tetap bernama 'full'/'baseline' agar kompatibel dengan app.py."""
    nama = mode if arsitektur == "efficientnetb0" else f"{mode}_{arsitektur}"
    return nama if seed == SEED else f"{nama}_s{seed}"


# Pencegahan kebocoran data (prepare_data.py)
AMBANG_DUPLIKAT = 4     # jarak Hamming dHash (0-64); <= ambang dianggap foto hampir kembar
N_FOLD_SPLIT = 20       # StratifiedGroupKFold: 3 fold uji (15%), 3 fold validasi (15%), 14 fold latih (70%)

# Diagnosis overfitting (train.py): selisih akurasi latih(bersih) - validasi
GAP_OVERFIT_SEDANG = 0.05
GAP_OVERFIT_TINGGI = 0.10
