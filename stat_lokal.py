import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FOLDER = Path(sys.argv[1] if len(sys.argv) > 1 else "data_lokal")
SUMBER = sys.argv[2] if len(sys.argv) > 2 else "Lokal"
OUT = Path("hasil")
OUT.mkdir(exist_ok=True)
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

rows = []  # detail per gambar
for p in sorted(FOLDER.rglob("*")):
    if p.suffix.lower() not in EXT:
        continue
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im)
        w, h = im.size
        gray = np.asarray(im.convert("L"), dtype=np.float32)
    rows.append({
        "file": str(p.relative_to(FOLDER)),
        "kelas": p.parent.name if p.parent != FOLDER else "",
        "lebar": w,
        "tinggi": h,
        "kecerahan": round(float(gray.mean()), 2),
    })

if not rows:
    sys.exit(f"Tidak ada gambar ditemukan di {FOLDER}")

# 1) Detail per gambar
detail_path = OUT / "statistik_lokal_detail.csv"
with open(detail_path, "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys())
    wr.writeheader()
    wr.writerows(rows)

# 2) Ringkasan (format tabel: Sumber, Atribut, Mean, Std, Min, Maks)
atribut = [("Lebar (px)", "lebar"), ("Tinggi (px)", "tinggi"),
           ("Kecerahan (0-255)", "kecerahan")]
ringkasan_path = OUT / "statistik_lokal.csv"
with open(ringkasan_path, "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["Sumber", "Atribut", "Mean", "Std", "Min", "Maks"])
    for nama, kunci in atribut:
        x = np.array([r[kunci] for r in rows], dtype=float)
        wr.writerow([SUMBER, nama,
                     f"{x.mean():.2f}", f"{x.std():.2f}",
                     f"{x.min():.2f}", f"{x.max():.2f}"])

print(f"{len(rows)} gambar diproses")
print("Ringkasan:", ringkasan_path)
print("Detail   :", detail_path)