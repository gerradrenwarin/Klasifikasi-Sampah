"""Pembanding machine learning klasik: fitur buatan tangan (histogram warna HSV + HOG sederhana) + SVM / Random Forest.

  python train_klasik.py --mode full --model svm
  python train_klasik.py --mode full --model rf
  python train_klasik.py --mode baseline --model svm

Membuat berkas hasil/*_ringkasan.json dengan format yang sama seperti evaluate.py, sehingga muncul di bandingkan.py.
"""
import argparse
import time

import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
from hasil_utils import simpan_hasil

UKURAN = 96     # sisi gambar untuk ekstraksi fitur
SEL = 8         # ukuran sel HOG (piksel)
BIN = 9         # jumlah bin orientasi


def fitur(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize((UKURAN, UKURAN), Image.BILINEAR)
    # 1) histogram warna HSV (8x4x4 = 128 dimensi)
    hsv = np.asarray(im.convert("HSV")).reshape(-1, 3).astype(np.float32)
    hist, _ = np.histogramdd(hsv, bins=(8, 4, 4), range=((0, 256), (0, 256), (0, 256)))
    hist = hist.ravel() / hist.sum()
    # 2) HOG sederhana: histogram orientasi gradien per sel 8x8, dinormalisasi per sel
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * BIN
    idx = np.minimum(ang.astype(int), BIN - 1)
    n = UKURAN // SEL
    h = np.zeros((n, n, BIN), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            m = mag[i * SEL:(i + 1) * SEL, j * SEL:(j + 1) * SEL].ravel()
            b = idx[i * SEL:(i + 1) * SEL, j * SEL:(j + 1) * SEL].ravel()
            h[i, j] = np.bincount(b, weights=m, minlength=BIN)
    h = h / (np.linalg.norm(h, axis=2, keepdims=True) + 1e-6)
    return np.concatenate([hist, h.ravel()])


def model_klasik(nama):
    if nama == "svm":
        clf = SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")
    else:
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=config.SEED)
    return make_pipeline(StandardScaler(), clf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "full"], default="full")
    ap.add_argument("--model", choices=["svm", "rf"], default="svm")
    a = ap.parse_args()
    nama = f"{a.mode}_{a.model}"

    import pandas as pd
    df = pd.read_csv(config.MANIFEST)
    if a.mode == "baseline":
        kelas = config.KELAS_TRASHNET
        latih = df[(df.split == "train") & (df.sumber == "trashnet") & df.kelas.isin(kelas)]
    else:
        kelas = config.KELAS
        latih = df[df.split == "train"]
    idx = {k: i for i, k in enumerate(kelas)}

    print(f"[{nama}] ekstraksi fitur {len(latih)} gambar latih ...")
    X = np.stack([fitur(p) for p in latih.path])
    y = latih.kelas.map(idx).values
    mulai = time.time()
    model = model_klasik(a.model).fit(X, y)
    durasi = time.time() - mulai
    print(f"Pelatihan selesai dalam {durasi:.1f} detik; dimensi fitur = {X.shape[1]}")

    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "kelas": kelas}, config.MODEL_DIR / f"{nama}.joblib")
    ukuran_mb = round((config.MODEL_DIR / f"{nama}.joblib").stat().st_size / 1e6, 2)

    # waktu inferensi satu gambar (ekstraksi fitur + prediksi), rata-rata 20 kali
    contoh = latih.path.iloc[0]
    t0 = time.perf_counter()
    for _ in range(20):
        model.predict(fitur(contoh)[None, :])
    ms = (time.perf_counter() - t0) / 20 * 1000

    skenario = [("semua", True), ("trashnet", True), ("lokal", True)] if a.mode == "baseline" \
        else [("semua", False), ("trashnet", True), ("lokal", True)]
    for sumber, lima in skenario:
        uji = df[df.split == "test"]
        if sumber != "semua":
            uji = uji[uji.sumber == sumber]
        if lima:
            uji = uji[uji.kelas.isin(config.KELAS_TRASHNET)]
        uji = uji.reset_index(drop=True)
        if uji.empty:
            continue
        Xt = np.stack([fitur(p) for p in uji.path])
        y_true = uji.kelas.map(idx).values
        y_pred = model.predict(Xt)
        tag = f"{nama}_{sumber}_{'5kelas' if lima else '6kelas'}"
        r = simpan_hasil(tag, uji, kelas, y_true, y_pred, None,
                         {"arsitektur": a.model, "parameter": None, "ukuran_mb": ukuran_mb, "ms_per_gambar": round(ms, 1)})
        print(f"  {tag}: n={r['n']}, accuracy={r['accuracy']}, macro-F1={r['macro_f1']}")


if __name__ == "__main__":
    main()
