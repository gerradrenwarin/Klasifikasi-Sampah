"""Grafik kurva training: akurasi, loss, dan selisih latih-validasi (indikator overfitting).

Dipanggil otomatis oleh train.py. Bisa juga dijalankan ulang tanpa melatih lagi:

  python kurva.py --mode full

(membaca hasil/<mode>_log_epoch.csv dan menulis hasil/<mode>_kurva_training.png)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from catat import BATAS_OVERFIT, BATAS_RINGAN, epoch_terpilih, nilai_overfitting

WARNA = {"tidak ada indikasi": "#2e7d32", "ringan": "#d98200", "overfitting": "#c62828"}
KETERANGAN = {
    "tidak ada indikasi": "TIDAK ADA INDIKASI OVERFITTING",
    "ringan": "OVERFITTING RINGAN",
    "overfitting": "OVERFITTING",
}


def gambar_kurva(hist, n_tahap1, path, judul=""):
    n = len(hist["loss"])
    ep = np.arange(1, n + 1)
    tr_acc, va_acc = np.array(hist["accuracy"]), np.array(hist["val_accuracy"])
    tr_loss, va_loss = np.array(hist["loss"]), np.array(hist["val_loss"])
    pilih = epoch_terpilih(list(va_loss), n_tahap1)
    selisih = (tr_acc - va_acc) * 100                      # dalam poin persentase
    status = nilai_overfitting(selisih[pilih] / 100)
    warna = WARNA[status]

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    garis_ft = n_tahap1 + 0.5 if 0 < n_tahap1 < n else None

    for a, (tr, va, nama) in zip(ax[:2], [(tr_acc, va_acc, "Akurasi"), (tr_loss, va_loss, "Loss")]):
        a.plot(ep, tr, label="latih", color="#1565c0", lw=2)
        a.plot(ep, va, label="validasi", color="#ef6c00", lw=2)
        a.fill_between(ep, tr, va, color="gray", alpha=0.15, label="selisih")
        a.scatter([ep[pilih]], [va[pilih]], marker="*", s=220, color=warna, zorder=5,
                  edgecolor="black", label=f"epoch terpilih ({ep[pilih]})")
        if garis_ft:
            a.axvline(garis_ft, color="gray", ls="--", lw=1, label="mulai fine-tuning")
        a.set_title(nama)
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)

    a = ax[2]
    top = max(15, float(np.nanmax(selisih)) + 2)
    bawah = min(-2, float(np.nanmin(selisih)) - 2)
    a.axhspan(bawah, BATAS_RINGAN * 100, color="#2e7d32", alpha=0.12)
    a.axhspan(BATAS_RINGAN * 100, BATAS_OVERFIT * 100, color="#f9a825", alpha=0.18)
    a.axhspan(BATAS_OVERFIT * 100, top, color="#c62828", alpha=0.12)
    a.axhline(BATAS_RINGAN * 100, color="#f9a825", ls="--", lw=1)
    a.axhline(BATAS_OVERFIT * 100, color="#c62828", ls="--", lw=1)
    a.plot(ep, selisih, color="black", lw=2, label="akurasi latih − validasi")
    a.scatter([ep[pilih]], [selisih[pilih]], marker="*", s=220, color=warna, zorder=5, edgecolor="black")
    if garis_ft:
        a.axvline(garis_ft, color="gray", ls="--", lw=1)
    a.set_ylim(bawah, top)
    a.set_title("Selisih akurasi latih − validasi (poin %)")
    a.set_xlabel("epoch")
    a.grid(alpha=0.3)
    a.text(0.02, 0.97, f"hijau  < {BATAS_RINGAN*100:.0f}: aman\nkuning {BATAS_RINGAN*100:.0f}–{BATAS_OVERFIT*100:.0f}: ringan\n"
           f"merah  > {BATAS_OVERFIT*100:.0f}: overfitting", transform=a.transAxes, va="top", fontsize=8,
           bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
    a.legend(loc="lower right", fontsize=8)

    kesimpulan = (f"{judul}  |  epoch terpilih {ep[pilih]}: akurasi latih {tr_acc[pilih]:.1%}, "
                  f"validasi {va_acc[pilih]:.1%}, selisih {selisih[pilih]:.1f} poin  →  {KETERANGAN[status]}")
    fig.suptitle(kesimpulan, fontsize=11, color=warna, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return status


def _muat_log(path):
    import pandas as pd
    df = pd.read_csv(path)
    hist = {k: df[k].tolist() for k in df.columns if k not in ("epoch", "tahap")}
    return hist, int((df.tahap == 1).sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "full"], default="full")
    a = ap.parse_args()
    hist, n1 = _muat_log(config.HASIL_DIR / f"{a.mode}_log_epoch.csv")
    out = config.HASIL_DIR / f"{a.mode}_kurva_training.png"
    st = gambar_kurva(hist, n1, out, f"Model {a.mode}")
    print(f"Grafik tersimpan: {out}  (status overfitting: {st})")
