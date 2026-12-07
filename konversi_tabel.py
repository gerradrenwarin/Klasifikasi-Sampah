"""Ubah hasil/statistik_dataset.csv (keluaran statistik_data.py) ke format Tabel 4.2.

Jalankan SETELAH statistik_data.py:   python konversi_tabel.py
Keluaran: hasil/tabel_4_2.csv
"""
from pathlib import Path

import pandas as pd

SUMBER_CSV = Path("hasil") / "statistik_dataset.csv"
# Kalau statistik_data.py tadi terkunci dan menyimpan ke nama cadangan:
if not SUMBER_CSV.exists():
    SUMBER_CSV = Path("hasil") / "statistik_dataset_baru.csv"

df = pd.read_csv(SUMBER_CSV)
print("File dibaca:", SUMBER_CSV)
print("Nilai sumber di CSV:", list(df["sumber"].unique()))

# sumber yang mengandung "trash" = TrashNet, sisanya = lokal
is_trash = df["sumber"].str.lower().str.contains("trash")
nama_trash = df.loc[is_trash, "sumber"].iloc[0]
lain = df.loc[~is_trash, "sumber"].unique()
if len(lain) != 1:
    raise SystemExit(f"Harus ada tepat 1 sumber non-TrashNet, ditemukan: {list(lain)}")
nama_lokal = lain[0]


def idr(x, d):
    """Format Indonesia: titik ribuan, koma desimal."""
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


label = {"lebar": "Lebar (px)", "tinggi": "Tinggi (px)",
         "kecerahan": "Kecerahan (0–255)", "keseragaman": "Std piksel tepi"}

n_t = int(df.loc[df.sumber == nama_trash, "n"].iloc[0])
n_l = int(df.loc[df.sumber == nama_lokal, "n"].iloc[0])

rows = []
for atr in df["atribut"].unique():
    t = df[(df.atribut == atr) & (df.sumber == nama_trash)].iloc[0]
    l = df[(df.atribut == atr) & (df.sumber == nama_lokal)].iloc[0]
    d = 0 if atr.startswith(("lebar", "tinggi")) else 2
    nm = next(v for k, v in label.items() if atr.startswith(k))
    rows.append({
        "Atribut": nm,
        f"TrashNet (n = {idr(n_t, 0)})": f"{idr(t['mean'], 2)} ± {idr(t['std'], 2)}",
        f"Lokal (n = {idr(n_l, 0)})": f"{idr(l['mean'], 2)} ± {idr(l['std'], 2)}",
        "Rentang lokal": f"{idr(l['min'], d)} – {idr(l['max'], d)}",
    })

out = pd.DataFrame(rows)
Path("hasil").mkdir(exist_ok=True)
out.to_csv("hasil/tabel_4_2.csv", index=False, encoding="utf-8-sig")
print(out.to_string(index=False))
print("\nTersimpan: hasil/tabel_4_2.csv")