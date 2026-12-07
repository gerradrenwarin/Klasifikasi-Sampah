"""Fungsi grafik untuk aplikasi Streamlit (hanya matplotlib/numpy/sklearn, tanpa TensorFlow).

Semua fungsi `fig_*` mengembalikan objek Figure; tampilkan dengan st.pyplot(fig).
"""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

from catat import BATAS_OVERFIT, BATAS_RINGAN, epoch_terpilih, nilai_overfitting
from kurva import gambar_kurva

WARNA = ["#1565c0", "#ef6c00", "#2e7d32", "#c62828", "#6a1b9a", "#00838f", "#5d4037"]


# ----------------------------------------------------------------------------------------------
# A. Detail satu prediksi
# ----------------------------------------------------------------------------------------------
def ukuran_keyakinan(prob):
    """Margin top1-top2 dan entropi ternormalisasi (0 = sangat yakin, 1 = sepenuhnya ragu)."""
    p = np.sort(np.asarray(prob, dtype="float64"))[::-1]
    margin = float(p[0] - p[1])
    ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
    return margin, ent


def fig_probabilitas(prob, kelas, ambang):
    urut = np.argsort(prob)
    fig, ax = plt.subplots(figsize=(6.5, 0.55 * len(kelas) + 1.2))
    warna = ["#2e7d32" if i == urut[-1] else "#90a4ae" for i in urut]
    bars = ax.barh([kelas[i] for i in urut], [prob[i] for i in urut], color=warna)
    ax.axvline(ambang, color="#c62828", ls="--", lw=1.2, label=f"ambang yakin ({ambang:.0%})")
    for b, i in zip(bars, urut):
        ax.text(min(prob[i] + 0.015, 0.93), b.get_y() + b.get_height() / 2, f"{prob[i]:.1%}",
                va="center", fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("probabilitas")
    ax.set_title("Probabilitas setiap kelas")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def fig_gradcam(gambar, heatmap, judul):
    """Gambar asli | heatmap | tumpang tindih."""
    from PIL import Image
    img = np.array(gambar.convert("RGB").resize((224, 224)))
    hm = np.array(Image.fromarray(np.uint8(255 * heatmap)).resize((224, 224), Image.BILINEAR)) / 255.0
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
    ax[0].imshow(img); ax[0].set_title("Gambar masukan")
    ax[1].imshow(hm, cmap="jet", vmin=0, vmax=1); ax[1].set_title("Peta perhatian (Grad-CAM)")
    ax[2].imshow(img); ax[2].imshow(hm, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax[2].set_title(judul)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------
# B. Kurva training (dari hasil/<model>_history.json)
# ----------------------------------------------------------------------------------------------
def fig_kurva_training(hist, n_tahap1, judul):
    """Pakai gambar_kurva() yang sudah ada (3 panel) lalu kembalikan bytes PNG + status overfitting."""
    buf = io.BytesIO()
    status = gambar_kurva(hist, n_tahap1, buf, judul)
    buf.seek(0)
    return buf.getvalue(), status


def fig_learning_rate(hist, n_tahap1):
    lr = hist.get("learning_rate") or hist.get("lr")
    if not lr:
        return None
    ep = np.arange(1, len(lr) + 1)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.step(ep, lr, where="post", color="#6a1b9a", lw=2)
    if 0 < n_tahap1 < len(lr):
        ax.axvline(n_tahap1 + 0.5, color="gray", ls="--", lw=1, label="mulai fine-tuning")
        ax.legend(fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("learning rate")
    ax.set_title("Learning rate per epoch")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def ringkasan_training(hist, n_tahap1):
    n = len(hist["loss"])
    p = epoch_terpilih(list(hist["val_loss"]), n_tahap1)
    selisih = float(hist["accuracy"][p] - hist["val_accuracy"][p])
    return {
        "n_epoch": n,
        "epoch_terpilih": p + 1,
        "train_acc": float(hist["accuracy"][p]),
        "val_acc": float(hist["val_accuracy"][p]),
        "train_loss": float(hist["loss"][p]),
        "val_loss": float(hist["val_loss"][p]),
        "selisih": selisih,
        "status": nilai_overfitting(selisih),
        "val_acc_maks": float(max(hist["val_accuracy"])),
        "val_acc_terakhir": float(hist["val_accuracy"][-1]),
        "train_acc_terakhir": float(hist["accuracy"][-1]),
    }


# ----------------------------------------------------------------------------------------------
# C. Evaluasi pada data uji (butuh y_true dan matriks probabilitas)
# ----------------------------------------------------------------------------------------------
def tabel_per_kelas(y_true, y_pred, kelas):
    import pandas as pd
    labels = list(range(len(kelas)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"kelas": kelas, "precision": p, "recall": r, "f1": f, "jumlah_data": s}).set_index("kelas")


def fig_cm(y_true, y_pred, kelas, normal=False):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(kelas)))
    data = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normal else cm
    fig, ax = plt.subplots(figsize=(5.8, 4.9))
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(kelas)), kelas, rotation=45, ha="right")
    ax.set_yticks(range(len(kelas)), kelas)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title("Confusion matrix" + (" (dinormalisasi per baris)" if normal else ""))
    ambang = data.max() / 2 if data.max() > 0 else 0.5
    for i in range(len(kelas)):
        for j in range(len(kelas)):
            t = f"{data[i, j]:.2f}" if normal else f"{int(data[i, j])}"
            ax.text(j, i, t, ha="center", va="center", fontsize=9,
                    color="white" if data[i, j] > ambang else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig, cm


def _onehot(y_true, n):
    return np.eye(n)[y_true]


def fig_roc(y_true, prob, kelas):
    """ROC one-vs-rest per kelas + rata-rata makro. Mengembalikan (fig, dict AUC)."""
    Y = _onehot(y_true, len(kelas))
    fig, ax = plt.subplots(figsize=(6, 5))
    auc = {}
    semua_fpr = np.linspace(0, 1, 201)
    tprs = []
    for i, k in enumerate(kelas):
        if Y[:, i].sum() == 0 or Y[:, i].sum() == len(Y):
            continue                                    # kelas tidak ada di data uji
        fpr, tpr, _ = roc_curve(Y[:, i], prob[:, i])
        auc[k] = float(roc_auc_score(Y[:, i], prob[:, i]))
        tprs.append(np.interp(semua_fpr, fpr, tpr))
        ax.plot(fpr, tpr, color=WARNA[i % len(WARNA)], lw=1.8, label=f"{k} (AUC {auc[k]:.3f})")
    if tprs:
        ax.plot(semua_fpr, np.mean(tprs, 0), color="black", lw=2.4, ls="--",
                label=f"rata-rata makro (AUC {np.mean(list(auc.values())):.3f})")
    ax.plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Kurva ROC (one-vs-rest)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, auc


def fig_pr(y_true, prob, kelas):
    """Precision-Recall one-vs-rest per kelas. Mengembalikan (fig, dict Average Precision)."""
    Y = _onehot(y_true, len(kelas))
    fig, ax = plt.subplots(figsize=(6, 5))
    ap = {}
    for i, k in enumerate(kelas):
        if Y[:, i].sum() == 0:
            continue
        p, r, _ = precision_recall_curve(Y[:, i], prob[:, i])
        ap[k] = float(average_precision_score(Y[:, i], prob[:, i]))
        ax.plot(r, p, color=WARNA[i % len(WARNA)], lw=1.8, label=f"{k} (AP {ap[k]:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.03)
    ax.set_title("Kurva Precision–Recall")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ap


def hitung_kalibrasi(y_true, prob, n_bin=10):
    """Reliability diagram berbasis keyakinan top-1. Mengembalikan (tengah_bin, akurasi_bin, n_bin, ECE)."""
    conf = prob.max(1)
    benar = (prob.argmax(1) == y_true).astype(float)
    tepi = np.linspace(0, 1, n_bin + 1)
    idx = np.clip(np.digitize(conf, tepi[1:-1]), 0, n_bin - 1)
    tengah, acc, jml = [], [], []
    ece = 0.0
    for b in range(n_bin):
        m = idx == b
        if m.sum() == 0:
            continue
        tengah.append(conf[m].mean())
        acc.append(benar[m].mean())
        jml.append(int(m.sum()))
        ece += m.mean() * abs(benar[m].mean() - conf[m].mean())
    return np.array(tengah), np.array(acc), np.array(jml), float(ece)


def fig_kalibrasi(y_true, prob):
    tengah, acc, jml, ece = hitung_kalibrasi(y_true, prob)
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot([0, 1], [0, 1], color="gray", ls="--", label="kalibrasi sempurna")
    ax.plot(tengah, acc, "o-", color="#1565c0", lw=2, label="model")
    for x, y, n in zip(tengah, acc, jml):
        ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
    ax.set_xlabel("rata-rata keyakinan model")
    ax.set_ylabel("akurasi sebenarnya")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Kurva kalibrasi (ECE = {ece:.3f})")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig, ece


def fig_hist_keyakinan(y_true, prob, ambang):
    conf = prob.max(1)
    benar = prob.argmax(1) == y_true
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(conf[benar], bins=bins, alpha=0.75, color="#2e7d32", label=f"prediksi benar ({benar.sum()})")
    if (~benar).any():
        ax.hist(conf[~benar], bins=bins, alpha=0.85, color="#c62828", label=f"prediksi salah ({(~benar).sum()})")
    ax.axvline(ambang, color="black", ls="--", lw=1, label=f"ambang yakin ({ambang:.0%})")
    ax.set_xlabel("keyakinan top-1")
    ax.set_ylabel("jumlah gambar")
    ax.set_title("Sebaran keyakinan: benar vs salah")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_f1_per_kelas(tabel):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(tabel))
    w = 0.26
    for j, (kol, warna) in enumerate([("precision", "#1565c0"), ("recall", "#ef6c00"), ("f1", "#2e7d32")]):
        ax.bar(x + (j - 1) * w, tabel[kol], w, label=kol, color=warna)
    ax.set_xticks(x, tabel.index, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Precision / recall / F1 per kelas")
    ax.legend(fontsize=8, ncol=3, loc="lower center")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def pasangan_tertukar(cm, kelas, maks=5):
    import pandas as pd
    baris = [{"benar": kelas[i], "diprediksi sebagai": kelas[j], "jumlah": int(cm[i, j]),
              "% dari kelas benar": round(100 * cm[i, j] / max(cm[i].sum(), 1), 1)}
             for i in range(len(kelas)) for j in range(len(kelas)) if i != j and cm[i, j] > 0]
    if not baris:
        return pd.DataFrame(columns=["benar", "diprediksi sebagai", "jumlah", "% dari kelas benar"])
    return pd.DataFrame(baris).sort_values("jumlah", ascending=False).head(maks).reset_index(drop=True)
