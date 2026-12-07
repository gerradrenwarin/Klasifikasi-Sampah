"""Buat hasil/tabel_4_6.csv dan hasil/tabel_4_7.csv dari file *_ringkasan.json.

Jalankan SETELAH evaluate.py untuk S2, S3, S4:   python tabel_4_6_4_7.py
"""
import csv
import glob
import json
from pathlib import Path

import pandas as pd

HASIL = Path("hasil")


def idr(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def idr_int(n):
    return f"{int(n):,}".replace(",", ".")


def cari_ringkasan(mode, sumber, kelas):
    """Cari hasil/<mode>_<sumber>_<kelas>_ringkasan.json (nama bisa sedikit berbeda)."""
    pola = f"{mode}_{sumber}_{kelas}*ringkasan.json"
    hit = sorted(glob.glob(str(HASIL / pola)))
    return Path(hit[0]) if hit else None


# kode, model, data uji, mode, sumber, kelas
SKENARIO = [
    ("S1", "Baseline", "TrashNet, 5 kelas", "baseline", "trashnet", "5kelas"),
    ("S2", "Baseline", "Foto lokal, 5 kelas", "baseline", "lokal", "5kelas"),
    ("S3", "Model akhir", "TrashNet, 5 kelas", "full", "trashnet", "5kelas"),
    ("S4", "Model akhir", "Foto lokal, 5 kelas", "full", "lokal", "5kelas"),
    ("S5", "Model akhir", "Gabungan, 6 kelas", "full", "semua", "6kelas"),
]

HASIL.mkdir(exist_ok=True)

# ---------------- Tabel 4.6 ----------------
rows46, hilang = [], []
for kode, model, data, mode, sumber, kelas in SKENARIO:
    p = cari_ringkasan(mode, sumber, kelas)
    if p is None:
        hilang.append((kode, f"python evaluate.py --mode {mode} --sumber {sumber}"
                             + (" --lima-kelas" if kelas == "5kelas" else "")))
        rows46.append([kode, model, data, "", "", ""])
        continue
    r = json.load(open(p, encoding="utf-8"))
    rows46.append([kode, model, data, idr_int(r["n"]),
                   idr(r["accuracy"]), idr(r["macro_f1"])])
    print(f"{kode}: dibaca dari {p.name}")

with open(HASIL / "tabel_4_6.csv", "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.writer(f)
    wr.writerow(["Kode", "Model", "Data uji", "N", "Accuracy", "Macro-F1"])
    wr.writerows(rows46)
print("Tersimpan: hasil/tabel_4_6.csv")
for kode, cmd in hilang:
    print(f"[!] {kode} belum ada. Jalankan: {cmd}")

# ---------------- Tabel 4.7 (S5) ----------------
p5 = cari_ringkasan("full", "semua", "6kelas")
if p5 is None:
    raise SystemExit("full_semua_6kelas_ringkasan.json tidak ditemukan.")
r = json.load(open(p5, encoding="utf-8"))

# jumlah uji per kelas dari laporan_per_kelas.csv (kalau ada kolom support/jumlah)
support = {}
lap = HASIL / "full_semua_6kelas_laporan_per_kelas.csv"
if lap.exists():
    d = pd.read_csv(lap)
    kol_kelas = d.columns[0]
    kol_n = next((c for c in d.columns if any(s in c.lower() for s in ("support", "jumlah", "n_"))), None)
    if kol_n:
        support = dict(zip(d[kol_kelas].astype(str).str.lower(), d[kol_n]))

URUTAN = ["kaca", "kertas", "logam", "organik", "plastik", "residu"]
rows47 = []
for k in URUTAN:
    rows47.append([k.capitalize(),
                   idr(r["precision_per_kelas"][k]),
                   idr(r["recall_per_kelas"][k]),
                   idr(r["f1_per_kelas"][k]),
                   idr_int(support[k]) if k in support else ""])

prec = sum(r["precision_per_kelas"][k] for k in URUTAN) / len(URUTAN)
rec = sum(r["recall_per_kelas"][k] for k in URUTAN) / len(URUTAN)
f1 = sum(r["f1_per_kelas"][k] for k in URUTAN) / len(URUTAN)
rows47.append(["Macro average", idr(prec), idr(rec), idr(f1), idr_int(r["n"])])

with open(HASIL / "tabel_4_7.csv", "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.writer(f)
    wr.writerow(["Kelas", "Precision", "Recall", "F1-score", "Jumlah uji"])
    wr.writerows(rows47)
print("Tersimpan: hasil/tabel_4_7.csv")
if not support:
    print("[!] Kolom jumlah uji per kelas tidak terbaca dari laporan_per_kelas.csv; "
          "isi manual dari dokumen (212, 411, 225, 93, 243, 160).")