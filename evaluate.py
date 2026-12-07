"""Evaluasi model pada data uji: accuracy, precision/recall/F1 per kelas, confusion matrix,
pasangan kelas yang paling sering tertukar, contoh gambar salah, ukuran model, dan waktu inferensi.

Contoh:
  python evaluate.py --mode full                                   # model utama, 6 kelas, semua sumber
  python evaluate.py --mode baseline --sumber lokal                # baseline diuji pada foto lokal
  python evaluate.py --mode full --sumber lokal --lima-kelas       # pembanding adil untuk baseline
  python evaluate.py --mode full --arsitektur mobilenetv2          # model pembanding
"""
import argparse
import json
import time

from tensorflow import keras

import config
from hasil_utils import simpan_hasil
from utils import buat_dataset, muat_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "full"], default="full")
    ap.add_argument("--arsitektur", choices=config.ARSITEKTUR, default="efficientnetb0")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sumber", choices=["semua", "trashnet", "lokal"], default="semua")
    ap.add_argument("--lima-kelas", action="store_true", help="batasi data uji ke 5 kelas TrashNet")
    a = ap.parse_args()

    nama = config.nama_model(a.mode, a.arsitektur, a.seed)
    path_model = config.MODEL_DIR / f"{nama}.keras"
    kelas = json.load(open(config.MODEL_DIR / f"{nama}_kelas.json"))
    model = keras.models.load_model(path_model)

    df = muat_manifest()
    df = df[df.split == a.split]
    if a.sumber != "semua":
        df = df[df.sumber == a.sumber]
    lima = a.lima_kelas or a.mode == "baseline"
    if lima:
        df = df[df.kelas.isin(config.KELAS_TRASHNET)]
    df = df.reset_index(drop=True)
    tag = f"{nama}_{a.sumber}_{'5kelas' if lima else '6kelas'}"
    print(f"[{tag}] {len(df)} gambar uji")

    ds = buat_dataset(df, kelas)
    prob = model.predict(ds, verbose=1)
    y_true = df.kelas.map({k: i for i, k in enumerate(kelas)}).values
    y_pred = prob.argmax(1)

    # waktu inferensi satu gambar (setelah pemanasan), rata-rata 20 kali
    x1 = next(iter(ds))[0][:1]
    for _ in range(3):
        model(x1, training=False)
    t0 = time.perf_counter()
    for _ in range(20):
        model(x1, training=False)
    ms = (time.perf_counter() - t0) / 20 * 1000

    extra = {"arsitektur": a.arsitektur, "parameter": int(model.count_params()),
             "ukuran_mb": round(path_model.stat().st_size / 1e6, 2), "ms_per_gambar": round(ms, 1)}
    ringkasan = simpan_hasil(tag, df, kelas, y_true, y_pred, prob.max(1), extra)
    print(json.dumps(ringkasan, indent=2, ensure_ascii=False))
    print(f"\nHasil lengkap tersimpan di {config.HASIL_DIR}/ (awalan {tag}_)")


if __name__ == "__main__":
    main()
