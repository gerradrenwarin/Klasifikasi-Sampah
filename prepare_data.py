"""Menyiapkan manifest dataset (path, kelas, sumber, orang, grup, split) dari TrashNet + foto lokal.

Pencegahan kebocoran data (data leakage):
  1) berkas rusak dibuang dan duplikat identik dibuang (MD5);
  2) foto HAMPIR KEMBAR (mis. dipotret berurutan dengan sudut nyaris sama) dikelompokkan memakai dHash,
     lalu satu kelompok selalu masuk ke SATU subset yang sama (StratifiedGroupKFold);
  3) opsional --orang-uji: seluruh foto lokal dari orang tertentu dijadikan data uji
     (menguji generalisasi ke pengambil foto baru).

Struktur masukan:
  <trashnet>/cardboard|glass|metal|paper|plastic|trash/*.jpg
  <lokal>/kaca|kertas|logam|organik|plastik|residu/<nama>_<nomor>.jpg   (min. 200 foto per kelas)

Contoh:
  python prepare_data.py --trashnet dataset-resized --lokal data_lokal
  python prepare_data.py --trashnet dataset-resized --lokal data_lokal --orang-uji budi
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

import config

EKSTENSI = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def orang_dari_nama(path):
    stem = Path(path).stem
    return stem.rsplit("_", 1)[0].lower() if "_" in stem else ""


def kumpulkan(root, sumber, pemetaan):
    baris = []
    for sub in sorted(Path(root).iterdir()):
        if not sub.is_dir():
            continue
        kelas = pemetaan.get(sub.name.lower())
        if kelas is None:
            print(f"[lewati] folder '{sub.name}' bukan kelas yang dikenal")
            continue
        for f in sorted(sub.rglob("*")):
            if f.suffix.lower() in EKSTENSI:
                baris.append({"path": str(f.resolve()), "kelas": kelas, "sumber": sumber,
                              "orang": orang_dari_nama(f) if sumber == "lokal" else ""})
    return baris


def gambar_valid(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def dhash(path):
    """Hash perseptual 64-bit: foto yang nyaris sama menghasilkan hash dengan jarak Hamming kecil."""
    with Image.open(path) as im:
        g = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def klaster_duplikat(hashes, ambang):
    """Union-find: gabungkan semua pasangan dengan jarak Hamming <= ambang. Mengembalikan id grup per gambar."""
    n = len(hashes)
    h = np.array(hashes, dtype=np.uint64)
    induk = np.arange(n)

    def cari(i):
        while induk[i] != i:
            induk[i] = induk[induk[i]]
            i = induk[i]
        return i

    blok = 200
    for s in range(0, n, blok):
        x = (h[s:s + blok, None] ^ h[None, :]).view(np.uint8).reshape(-1, n, 8)
        jarak = np.unpackbits(x, axis=2).sum(axis=2)
        for i, j in zip(*np.where(jarak <= ambang)):
            if s + i < j:
                a, b = cari(s + i), cari(j)
                if a != b:
                    induk[b] = a
    akar = np.array([cari(i) for i in range(n)])
    return pd.factorize(akar)[0]


def bagi(df, seed, orang_uji):
    df = df.copy()
    df["split"] = ""
    paksa = df.sumber.eq("lokal") & df.orang.isin(orang_uji) if orang_uji else pd.Series(False, index=df.index)
    df.loc[paksa, "split"] = "test"
    sisa = df[~paksa]
    strata = (sisa.kelas + "|" + sisa.sumber).values
    sgkf = StratifiedGroupKFold(n_splits=config.N_FOLD_SPLIT, shuffle=True, random_state=seed)
    fold = np.zeros(len(sisa), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(sisa, strata, groups=sisa.grup.values)):
        fold[idx] = k
    split = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
    df.loc[~paksa, "split"] = split
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trashnet", required=True, help="folder TrashNet (dataset-resized)")
    ap.add_argument("--lokal", required=True, help="folder foto lokal per kelas")
    ap.add_argument("--orang-uji", default="", help="nama pengambil foto (dipisah koma) yang seluruh fotonya jadi data uji")
    ap.add_argument("--ambang-duplikat", type=int, default=config.AMBANG_DUPLIKAT)
    a = ap.parse_args()

    baris = kumpulkan(a.trashnet, "trashnet", config.PEMETAAN_TRASHNET)
    baris += kumpulkan(a.lokal, "lokal", {k: k for k in config.KELAS})
    df = pd.DataFrame(baris)
    print(f"Ditemukan {len(df)} file gambar")

    df = df[df["path"].map(gambar_valid)].reset_index(drop=True)
    print(f"Setelah membuang file rusak: {len(df)}")

    df["hash"] = df["path"].map(md5)
    sebelum = len(df)
    df = df.drop_duplicates("hash").drop(columns="hash").reset_index(drop=True)
    print(f"Duplikat identik (MD5) dibuang: {sebelum - len(df)}")

    lokal = df[df.sumber == "lokal"].kelas.value_counts()
    for k in config.KELAS:
        if lokal.get(k, 0) < 200:
            print(f"[peringatan] foto lokal kelas '{k}' baru {lokal.get(k, 0)} (target minimal 200)")

    print("Menghitung dHash dan mengelompokkan foto hampir kembar ...")
    df["grup"] = klaster_duplikat([dhash(p) for p in df.path], a.ambang_duplikat)
    ukuran = df.groupby("grup").size()
    kembar = ukuran[ukuran > 1]
    print(f"Kelompok foto hampir kembar: {len(kembar)} kelompok, mencakup {int(kembar.sum())} foto "
          f"(terbesar: {int(ukuran.max())} foto)")
    if ukuran.max() > 0.05 * len(df):
        print("[peringatan] ada kelompok sangat besar (> 5% data); turunkan --ambang-duplikat bila tidak wajar")
    konflik = df.groupby("grup").kelas.nunique()
    if (konflik > 1).any():
        print(f"[peringatan] {(konflik > 1).sum()} kelompok berisi foto mirip dengan label BERBEDA -> periksa pelabelan")

    orang_uji = [x.strip().lower() for x in a.orang_uji.split(",") if x.strip()]
    df = bagi(df, config.SEED, orang_uji)

    # verifikasi: tidak ada kelompok yang terbelah di lebih dari satu subset (kecuali orang-uji paksa)
    terbelah = df[~(df.sumber.eq("lokal") & df.orang.isin(orang_uji))].groupby("grup").split.nunique()
    assert (terbelah <= 1).all(), "kelompok foto hampir kembar terbelah di beberapa subset!"
    print("Verifikasi kebocoran: tidak ada foto hampir kembar yang terbelah antar subset.")

    config.DATA_DIR.mkdir(exist_ok=True)
    config.HASIL_DIR.mkdir(exist_ok=True)
    df.to_csv(config.MANIFEST, index=False)
    laporan = (df[df.grup.isin(kembar.index)].sort_values(["grup", "split"])
               [["grup", "kelas", "sumber", "orang", "split", "path"]])
    laporan.to_csv(config.HASIL_DIR / "laporan_foto_hampir_kembar.csv", index=False)

    print("\nJumlah gambar per kelas x sumber x split:")
    print(pd.crosstab([df.kelas, df.sumber], df.split, margins=True))
    if (df.sumber == "lokal").any():
        print("\nFoto lokal per pengambil foto x split:")
        print(pd.crosstab(df[df.sumber == "lokal"].orang, df[df.sumber == "lokal"].split))
    print(f"\nManifest disimpan di {config.MANIFEST}; laporan foto hampir kembar di {config.HASIL_DIR}/laporan_foto_hampir_kembar.csv")


if __name__ == "__main__":
    main()
