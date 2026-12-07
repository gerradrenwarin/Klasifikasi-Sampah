"""Latih (jika perlu), evaluasi, dan bandingkan CNN dari nol vs EfficientNetB0 dengan data uji yang sama."""
import argparse
import json
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["baseline", "full"], default="baseline")
ap.add_argument("--latih-ulang", action="store_true", help="paksa melatih ulang CNN meski modelnya sudah ada")
a = ap.parse_args()

sumber = "trashnet" if a.mode == "baseline" else "semua"
lima = a.mode == "baseline"
ARS = {"efficientnetb0": "EfficientNetB0", "cnn_scratch": "CNN dari nol"}


def jalankan(*args):
    print(">>", " ".join(args))
    subprocess.run([sys.executable, *args], check=True)


# 1) pastikan kedua model ada & sudah dievaluasi pada data uji yang sama
for ars in ARS:
    nama = config.nama_model(a.mode, ars)
    if not (config.MODEL_DIR / f"{nama}.keras").exists() or (ars == "cnn_scratch" and a.latih_ulang):
        jalankan("train.py", "--mode", a.mode, "--arsitektur", ars)
    tag = f"{nama}_{sumber}_{'5kelas' if lima else '6kelas'}"
    if not (config.HASIL_DIR / f"{tag}_ringkasan.json").exists() or (ars == "cnn_scratch" and a.latih_ulang):
        jalankan("evaluate.py", "--mode", a.mode, "--arsitektur", ars, "--sumber", sumber)

# 2) kumpulkan hasil
rin, his = {}, {}
for ars in ARS:
    nama = config.nama_model(a.mode, ars)
    tag = f"{nama}_{sumber}_{'5kelas' if lima else '6kelas'}"
    rin[ars] = json.load(open(config.HASIL_DIR / f"{tag}_ringkasan.json"))
    his[ars] = json.load(open(config.HASIL_DIR / f"{nama}_history.json"))

# 3) tabel ringkasan
baris = []
for ars, nm in ARS.items():
    r, h = rin[ars], his[ars]
    baris.append({"Model": nm, "N uji": r["n"], "Accuracy": r["accuracy"], "Balanced acc": r.get("balanced_accuracy"),
                  "Macro-F1": r["macro_f1"], "Weighted-F1": r.get("weighted_f1"), "Parameter": r["parameter"],
                  "Ukuran (MB)": r["ukuran_mb"], "ms/gambar": r["ms_per_gambar"],
                  "Waktu latih (menit)": round(h["durasi_detik"] / 60, 1), "Epoch": len(h["history"]["loss"]),
                  "Overfitting": h.get("diagnosis", {}).get("tingkat_overfitting", "-")})
ringkas = pd.DataFrame(baris)
kelas = list(rin["efficientnetb0"]["f1_per_kelas"])
f1 = pd.DataFrame({ARS[k]: rin[k]["f1_per_kelas"] for k in ARS}).loc[kelas]
f1["Selisih (Eff - CNN)"] = f1["EfficientNetB0"] - f1["CNN dari nol"]

print("\n" + ringkas.to_string(index=False))
print("\nF1 per kelas:\n" + f1.round(4).to_string())
ringkas.to_csv(config.HASIL_DIR / f"perbandingan_{a.mode}.csv", index=False)
f1.to_csv(config.HASIL_DIR / f"perbandingan_{a.mode}_f1_per_kelas.csv")

# 4) grafik: kurva akurasi validasi, kurva loss validasi, F1 per kelas
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for ars, nm in ARS.items():
    hh = his[ars]["history"]
    ax[0].plot(np.arange(1, len(hh["val_accuracy"]) + 1), hh["val_accuracy"], label=nm)
    ax[1].plot(np.arange(1, len(hh["val_loss"]) + 1), hh["val_loss"], label=nm)
ax[0].set(title="Akurasi validasi", xlabel="epoch")
ax[1].set(title="Loss validasi", xlabel="epoch")
for x in ax[:2]:
    x.legend(); x.grid(alpha=0.3)
w = 0.38
xs = np.arange(len(kelas))
ax[2].bar(xs - w / 2, f1["EfficientNetB0"], w, label="EfficientNetB0")
ax[2].bar(xs + w / 2, f1["CNN dari nol"], w, label="CNN dari nol")
ax[2].set_xticks(xs, kelas, rotation=30)
ax[2].set(title="F1 per kelas (data uji)", ylim=(0, 1.05))
ax[2].legend(); ax[2].grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(config.HASIL_DIR / f"perbandingan_{a.mode}.png", dpi=200)
print(f"\nTersimpan: hasil/perbandingan_{a.mode}.csv, _f1_per_kelas.csv, .png")