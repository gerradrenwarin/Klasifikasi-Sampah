"""Memeriksa konsistensi preprocessing antara pelatihan dan aplikasi, serta bahayanya skala yang salah.

  python cek_preprocessing.py --mode full --n 30
  python cek_preprocessing.py --mode full --n 30 --demo-salah   # tunjukkan efek normalisasi ganda (/255)
"""
import argparse
import json

import numpy as np
from PIL import Image
from tensorflow import keras

import config
from utils import muat_gambar, muat_manifest, praproses_pil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "full"], default="full")
    ap.add_argument("--arsitektur", choices=config.ARSITEKTUR, default="efficientnetb0")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--demo-salah", action="store_true")
    a = ap.parse_args()
    nama = config.nama_model(a.mode, a.arsitektur)
    kelas = json.load(open(config.MODEL_DIR / f"{nama}_kelas.json"))
    model = keras.models.load_model(config.MODEL_DIR / f"{nama}.keras")

    df = muat_manifest()
    df = df[(df.split == "test") & df.kelas.isin(kelas)].sample(min(a.n, 10**9), random_state=config.SEED)
    sama, selisih_piksel, selisih_prob, benar_pipe, benar_app, cocok_salah = 0, [], [], 0, 0, 0
    for _, r in df.iterrows():
        x_pipe = muat_gambar(r.path).numpy()[None]                    # jalur pelatihan/evaluasi
        x_app = praproses_pil(Image.open(r.path))                      # jalur aplikasi
        selisih_piksel.append(float(np.abs(x_pipe - x_app).max()))
        p1 = model.predict(x_pipe, verbose=0)[0]
        p2 = model.predict(x_app, verbose=0)[0]
        selisih_prob.append(float(np.abs(p1 - p2).max()))
        sama += int(p1.argmax() == p2.argmax())
        benar_pipe += int(kelas[p1.argmax()] == r.kelas)
        benar_app += int(kelas[p2.argmax()] == r.kelas)
        if a.demo_salah:
            p3 = model.predict(x_pipe / 255.0, verbose=0)[0]           # skala SALAH (normalisasi ganda)
            cocok_salah += int(p3.argmax() == p1.argmax())
    n = len(df)
    print(f"Rentang piksel jalur pelatihan : min={x_pipe.min():.1f} max={x_pipe.max():.1f} (harus 0-255)")
    print(f"Selisih piksel maksimum pelatihan vs aplikasi : {max(selisih_piksel):.2f} (kecil; beda decoder JPEG wajar)")
    print(f"Selisih probabilitas maksimum                  : {max(selisih_prob):.4f}")
    print(f"Prediksi sama pelatihan vs aplikasi            : {sama}/{n}")
    print(f"Akurasi pada sampel: jalur pelatihan {benar_pipe}/{n}, jalur aplikasi {benar_app}/{n}")
    if a.demo_salah:
        print(f"Prediksi tetap sama bila masukan dibagi 255 lagi (SALAH): {cocok_salah}/{n}  -> makin kecil makin parah")
    if sama < n:
        print("[peringatan] ada prediksi yang berbeda; periksa perbedaan preprocessing")


if __name__ == "__main__":
    main()
