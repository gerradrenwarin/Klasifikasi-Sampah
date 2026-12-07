"""Menampilkan tabel perbandingan semua ringkasan evaluasi di folder hasil/ (format Markdown),
termasuk akurasi 'tebak kelas terbanyak' sebagai garis dasar paling sederhana, dan selisih domain TrashNet vs lokal.

Tambahkan --skenario untuk menyaring, mis.:  python bandingkan.py --skenario lokal_5kelas
"""
import argparse
import json
import re

import config

ap = argparse.ArgumentParser()
ap.add_argument("--skenario", default="", help="teks yang harus ada pada nama skenario, mis. lokal_5kelas")
a = ap.parse_args()

semua = [json.load(open(p)) for p in sorted(config.HASIL_DIR.glob("*_ringkasan.json"))]
rows = [r for r in semua if a.skenario in r["tag"]]
if not rows:
    raise SystemExit("Belum ada berkas *_ringkasan.json yang cocok. Jalankan evaluate.py / train_klasik.py dulu.")
fmt = lambda v, f="{}": "-" if v is None else f.format(v)
print("| Skenario | N uji | Accuracy | Balanced acc | Macro-F1 | Acc. tebak mayoritas | Parameter | Ukuran (MB) | ms/gambar |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['tag']} | {r['n']} | {r['accuracy']:.4f} | {fmt(r.get('balanced_accuracy'), '{:.4f}')} | {r['macro_f1']:.4f} | "
          f"{fmt(r.get('akurasi_mayoritas'), '{:.4f}')} | {fmt(r.get('parameter'), '{:,}')} | {fmt(r.get('ukuran_mb'))} | {fmt(r.get('ms_per_gambar'))} |")

# selisih domain: model yang sama diuji pada foto TrashNet vs foto lokal (5 kelas)
pola = re.compile(r"^(?P<nama>.+)_(?P<sumber>semua|trashnet|lokal)_(?P<k>[56]kelas)$")
peta = {}
for r in semua:
    m = pola.match(r["tag"])
    if m and m["k"] == "5kelas":
        peta.setdefault(m["nama"], {})[m["sumber"]] = r
baris = [(n, d["trashnet"], d["lokal"]) for n, d in peta.items() if "trashnet" in d and "lokal" in d]
if baris:
    print("\nSelisih domain (TrashNet - lokal, 5 kelas); selisih besar = model sulit digeneralisasi ke foto lokal:")
    print("| Model | Acc TrashNet | Acc lokal | Selisih acc | Selisih macro-F1 |")
    print("|---|---|---|---|---|")
    for n, t, l in baris:
        print(f"| {n} | {t['accuracy']:.4f} | {l['accuracy']:.4f} | {t['accuracy'] - l['accuracy']:+.4f} | {t['macro_f1'] - l['macro_f1']:+.4f} |")
    