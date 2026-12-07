"""Statistik deskriptif dataset dan statistik sebelum/sesudah preprocessing (untuk BAB 3.2, 3.3, 4.1).

Jalankan setelah prepare_data.py:   python statistik_data.py
Keluaran di hasil/: distribusi_kelas.png, statistik_dataset.csv, statistik_preprocessing.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import config

N_SAMPEL = 300   # jumlah gambar acak (train) untuk statistik piksel
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225])   # normalisasi ImageNet


def ringkas(x):
    x = np.asarray(x, dtype=float)
    return {"mean": x.mean(), "std": x.std(), "min": x.min(), "max": x.max()}


def main():
    df = pd.read_csv(config.MANIFEST)
    config.HASIL_DIR.mkdir(exist_ok=True)

    # 1) distribusi kelas per sumber dan per split
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    pd.crosstab(df.kelas, df.sumber).reindex(config.KELAS).fillna(0).plot.bar(stacked=True, ax=ax[0], rot=45)
    ax[0].set_title("Jumlah gambar per kelas dan sumber"); ax[0].set_xlabel(""); ax[0].set_ylabel("jumlah")
    pd.crosstab(df.kelas, df.split)[["train", "val", "test"]].reindex(config.KELAS).fillna(0).plot.bar(ax=ax[1], rot=45)
    ax[1].set_title("Jumlah gambar per kelas dan subset"); ax[1].set_xlabel("")
    fig.tight_layout(); fig.savefig(config.HASIL_DIR / "distribusi_kelas.png", dpi=200); plt.close(fig)

    # 2) statistik ukuran dan kecerahan gambar mentah, per sumber
    baris = []
    for sumber, g in df.groupby("sumber"):
        w, h, cerah, tepi = [], [], [], []
        for p in g.path:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im)
                w.append(im.width); h.append(im.height)
                g64 = np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32)
                cerah.append(g64.mean())
                bingkai = np.concatenate([g64[:6].ravel(), g64[-6:].ravel(), g64[:, :6].ravel(), g64[:, -6:].ravel()])
                tepi.append(bingkai.std())          # kecil = latar polos/seragam (ciri TrashNet)
        for nama, v in [("lebar (px)", w), ("tinggi (px)", h), ("kecerahan (0-255)", cerah),
                          ("keseragaman latar: std piksel tepi (kecil = polos)", tepi)]:
            baris.append({"sumber": sumber, "atribut": nama, "n": len(v), **ringkas(v)})
    pd.DataFrame(baris).round(2).to_csv(config.HASIL_DIR / "statistik_dataset.csv", index=False)

    # 3) statistik piksel pada tiap tahap preprocessing (sampel acak dari data latih)
    s = df[df.split == "train"].sample(min(N_SAMPEL, (df.split == "train").sum()), random_state=config.SEED)
    tahap = {"1. asli (0-255)": [], "2. setelah resize 224x224 (0-255)": [],
             "3. skala 0-1": [], "4. standardisasi ImageNet": []}
    for p in s.path:
        with Image.open(p) as im:
            a = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.float32)
            r = np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize(config.IMG_SIZE, Image.BILINEAR), dtype=np.float32)
        tahap["1. asli (0-255)"].append(a.reshape(-1, 3).mean(0))
        tahap["2. setelah resize 224x224 (0-255)"].append(r.reshape(-1, 3).mean(0))
        tahap["3. skala 0-1"].append((r / 255.0).reshape(-1, 3).mean(0))
        tahap["4. standardisasi ImageNet"].append((((r / 255.0) - MEAN) / STD).reshape(-1, 3).mean(0))
    out = []
    for nama, v in tahap.items():
        v = np.array(v)                       # rata-rata piksel per gambar (R,G,B)
        out.append({"tahap": nama, "n_gambar": len(v), **{k: val for k, val in ringkas(v.mean(1)).items()}})
    pd.DataFrame(out).round(3).to_csv(config.HASIL_DIR / "statistik_preprocessing.csv", index=False)
    print("Selesai. Lihat hasil/distribusi_kelas.png, statistik_dataset.csv, statistik_preprocessing.csv")


if __name__ == "__main__":
    main()
