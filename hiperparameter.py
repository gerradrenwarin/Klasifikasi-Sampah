import csv
from pathlib import Path

OUT = Path("hasil")
OUT.mkdir(exist_ok=True)

# Ubah nilai di sini kalau konfigurasi training-mu berbeda
LR1, LR2 = 1e-3, 1e-5
EPOCH1, EPOCH2 = 10, 20
BATCH = 32
DROPOUT = 0.3
SEED = 42
LAYER_TERAKHIR = 40
LR_MIN = 1e-7

def fmt(x):
    return str(x).replace(".", ",")

def lr(x):
    # 0.001 -> "1 x 10^-3"
    mant, exp = f"{x:.0e}".split("e")
    return f"{mant} x 10^{int(exp)}"

baris = [
    ("Lapisan yang dilatih",
     "Kepala klasifikasi; backbone dibekukan",
     f"{LAYER_TERAKHIR} lapisan terakhir backbone; batch normalization tetap beku"),
    ("Learning rate (Adam)", lr(LR1), lr(LR2)),
    ("Epoch maksimum", EPOCH1, EPOCH2),
    ("Batch size", BATCH, BATCH),
    ("Loss", "Sparse categorical cross-entropy dengan bobot kelas", "Sama"),
    ("Early stopping", "Pantau val_loss, sabar 5 epoch, kembalikan bobot terbaik", "Sama"),
    ("Penurunan learning rate",
     f"Faktor 0,3, sabar 2 epoch (minimum {lr(LR_MIN)})", "Sama"),
    ("Dropout", fmt(DROPOUT), fmt(DROPOUT)),
    ("Seed acak", SEED, SEED),
]

path = OUT / "hiperparameter.csv"
with open(path, "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.writer(f)
    wr.writerow(["Parameter", "Tahap 1 (kepala klasifikasi)", "Tahap 2 (fine-tuning)"])
    wr.writerows(baris)

print("Tersimpan:", path)