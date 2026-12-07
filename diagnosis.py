"""Buat hasil/tabel_4_3.csv (Tabel 4.3) dari hasil/full_history.json.

Jalankan:  python tabel_4_3.py
"""
import csv
import json
from pathlib import Path

SUMBER = Path("hasil") / "full_history.json"
OUT = Path("hasil") / "tabel_4_3.csv"

h = json.load(open(SUMBER, encoding="utf-8"))
diag = h["diagnosis"]

print("Isi 'diagnosis' di full_history.json:")
print(json.dumps(diag, indent=1, ensure_ascii=False))
print()


def idr(x, d):
    return f"{x:.{d}f}".replace(".", ",")


def cari(d, *kata):
    """Cari nilai angka pada kunci yang mengandung semua kata (tanpa membedakan huruf besar/kecil)."""
    for k, v in d.items():
        if all(s in k.lower() for s in kata) and isinstance(v, (int, float)):
            return float(v)
    return None


# --- Epoch: panjang riwayat (tahap 1 + tahap 2 digabung) ---
riwayat = h["history"]
if isinstance(riwayat, dict):
    daftar = [v for v in riwayat.values() if isinstance(v, list)]
    epoch = len(daftar[0]) if daftar else None
else:
    epoch = len(riwayat)

# --- Durasi ---
durasi = h["durasi_detik"] / 60.0

# --- Akurasi latih bersih dan validasi dari diagnosis ---
latih = (cari(diag, "latih", "bersih") or cari(diag, "train", "clean")
         or cari(diag, "latih") or cari(diag, "train"))
val = cari(diag, "val")

if latih is None or val is None or epoch is None:
    raise SystemExit(
        "Tidak bisa mengenali kunci otomatis. Kirim isi 'diagnosis' yang tercetak di atas, "
        "lalu saya sesuaikan skrip ini.")

selisih = cari(diag, "selisih") or cari(diag, "gap") or (latih - val)
status = "Tinggi" if selisih >= 0.10 else "Sedang" if selisih >= 0.05 else "Rendah"

rows = [
    ["Baseline (5 kelas)", 30, "15,8", "0,9891", "0,9124", "0,0767", "Sedang"],
    ["Model akhir (6 kelas)", epoch, idr(durasi, 1), idr(latih, 4),
     idr(val, 4), idr(selisih, 4), status],
]

Path("hasil").mkdir(exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.writer(f)
    wr.writerow(["Model", "Epoch", "Durasi (menit)", "Akurasi latih bersih",
                 "Akurasi validasi", "Selisih", "Status"])
    wr.writerows(rows)

print("Tersimpan:", OUT)
print(rows[1])