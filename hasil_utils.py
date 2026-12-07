"""Penyimpanan hasil evaluasi yang dipakai bersama oleh evaluate.py dan train_klasik.py (tanpa TensorFlow)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

import config


def plot_cm(cm, kelas, judul, path, normal=False):
    data = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normal else cm
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(kelas)), kelas, rotation=45, ha="right")
    ax.set_yticks(range(len(kelas)), kelas)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(judul)
    ambang = data.max() / 2 if data.max() > 0 else 0.5
    for i in range(len(kelas)):
        for j in range(len(kelas)):
            teks = f"{data[i, j]:.2f}" if normal else f"{int(data[i, j])}"
            ax.text(j, i, teks, ha="center", va="center", fontsize=9,
                    color="white" if data[i, j] > ambang else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def grid_salah(df_salah, path, maks=24):
    contoh = df_salah.sort_values("keyakinan", ascending=False).head(maks)
    if contoh.empty:
        return
    kolom = 6
    baris = int(np.ceil(len(contoh) / kolom))
    fig, axes = plt.subplots(baris, kolom, figsize=(2.2 * kolom, 2.6 * baris))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), contoh.iterrows()):
        ax.imshow(Image.open(r["path"]).convert("RGB"))
        ax.set_title(f"benar: {r['kelas']}\nprediksi: {r['prediksi']}\n({r['keyakinan']:.0%})", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grid_pasangan(d, kelas_a, kelas_b, path, maks=12):
    """Contoh kesalahan khusus satu pasangan kelas, dua arah (A diprediksi B dan B diprediksi A)."""
    ab = d[(d.kelas == kelas_a) & (d.prediksi == kelas_b)].sort_values("keyakinan", ascending=False).head(maks)
    ba = d[(d.kelas == kelas_b) & (d.prediksi == kelas_a)].sort_values("keyakinan", ascending=False).head(maks)
    if ab.empty and ba.empty:
        return
    kolom = 6
    fig, axes = plt.subplots(2, kolom, figsize=(2.2 * kolom, 5.6))
    for baris, (sub, judul) in enumerate([(ab, f"{kelas_a} -> diprediksi {kelas_b}"), (ba, f"{kelas_b} -> diprediksi {kelas_a}")]):
        for ax in axes[baris]:
            ax.axis("off")
        for ax, (_, r) in zip(axes[baris], sub.head(kolom).iterrows()):
            ax.imshow(Image.open(r["path"]).convert("RGB"))
            ax.set_title(f"{r['sumber']} ({r['keyakinan']:.0%})", fontsize=8)
        axes[baris][0].text(0, -0.15, judul, transform=axes[baris][0].transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def simpan_hasil(tag, df, kelas, y_true, y_pred, keyakinan=None, extra=None):
    """Simpan laporan per kelas, confusion matrix, pasangan tertukar, contoh salah, dan ringkasan JSON."""
    h = config.HASIL_DIR
    h.mkdir(exist_ok=True)
    acc = accuracy_score(y_true, y_pred)
    ada = sorted(set(y_true) | set(y_pred))            # hanya kelas yang muncul, agar macro-F1 tidak bias
    nama_ada = [kelas[i] for i in ada]
    lap = classification_report(y_true, y_pred, labels=ada, target_names=nama_ada, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(kelas)))

    pd.DataFrame(lap).T.round(4).to_csv(h / f"{tag}_laporan_per_kelas.csv")
    plot_cm(cm, kelas, f"Confusion matrix ({tag})", h / f"{tag}_cm.png")
    plot_cm(cm, kelas, f"Confusion matrix ternormalisasi ({tag})", h / f"{tag}_cm_norm.png", normal=True)

    terarah = [{"benar": kelas[i], "prediksi": kelas[j], "jumlah": int(cm[i, j]),
                "persen_dari_kelas_benar": round(100 * cm[i, j] / max(cm[i].sum(), 1), 2)}
               for i in range(len(kelas)) for j in range(len(kelas)) if i != j and cm[i, j] > 0]
    pd.DataFrame(terarah, columns=["benar", "prediksi", "jumlah", "persen_dari_kelas_benar"]) \
        .sort_values("jumlah", ascending=False).to_csv(h / f"{tag}_kesalahan_terarah.csv", index=False)
    pasangan = [{"kelas_a": kelas[i], "kelas_b": kelas[j], "jumlah_tertukar": int(cm[i, j] + cm[j, i])}
                for i in range(len(kelas)) for j in range(i + 1, len(kelas)) if cm[i, j] + cm[j, i] > 0]
    pd.DataFrame(pasangan, columns=["kelas_a", "kelas_b", "jumlah_tertukar"]) \
        .sort_values("jumlah_tertukar", ascending=False).to_csv(h / f"{tag}_pasangan_tertukar.csv", index=False)

    d = df.reset_index(drop=True).copy()
    d["prediksi"] = [kelas[i] for i in y_pred]
    d["keyakinan"] = keyakinan if keyakinan is not None else np.nan
    salah = d[d.kelas != d.prediksi]
    salah.to_csv(h / f"{tag}_salah_prediksi.csv", index=False)
    if keyakinan is not None:
        grid_salah(salah, h / f"{tag}_contoh_salah.png")
        if pasangan:
            teratas = max(pasangan, key=lambda x: x["jumlah_tertukar"])
            grid_pasangan(d.assign(prediksi=d.prediksi), teratas["kelas_a"], teratas["kelas_b"],
                          h / f"{tag}_pasangan_{teratas['kelas_a']}_{teratas['kelas_b']}.png")
    # tingkat salah per kelas x sumber: bukti domain shift (apakah kesalahan menumpuk pada foto lokal?)
    if "sumber" in d.columns:
        g = d.assign(salah=(d.kelas != d.prediksi)).groupby(["kelas", "sumber"]).salah.agg(["size", "sum"])
        g.columns = ["jumlah", "salah"]
        g["tingkat_salah"] = (g.salah / g.jumlah).round(4)
        g.reset_index().to_csv(h / f"{tag}_kesalahan_per_sumber.csv", index=False)

    mayoritas = float(np.bincount(np.asarray(y_true)).max() / len(y_true))   # akurasi bila selalu menebak kelas terbanyak
    ringkasan = {"tag": tag, "n": int(len(d)), "accuracy": round(float(acc), 4),
                 "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
                 "akurasi_mayoritas": round(mayoritas, 4),
                 "precision_per_kelas": {k: round(lap[k]["precision"], 4) for k in nama_ada},
                 "recall_per_kelas": {k: round(lap[k]["recall"], 4) for k in nama_ada},
                 "macro_f1": round(lap["macro avg"]["f1-score"], 4),
                 "weighted_f1": round(lap["weighted avg"]["f1-score"], 4),
                 "f1_per_kelas": {k: round(lap[k]["f1-score"], 4) for k in nama_ada}}
    ringkasan.update(extra or {})
    json.dump(ringkasan, open(h / f"{tag}_ringkasan.json", "w"), indent=2)
    return ringkasan
