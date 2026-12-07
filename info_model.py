"""Ringkasan arsitektur per lapisan (untuk tabel laporan) dan jumlah blok MBConv pada EfficientNet.

  python info_model.py --arsitektur efficientnetb0 --kelas 6
Keluaran: hasil/arsitektur_<arsitektur>.csv (tingkat model) dan hasil/arsitektur_<arsitektur>_backbone.csv (tiap lapisan backbone)
"""
import argparse
import re

import pandas as pd

import config
from train import bangun_model


def baris(lap):
    try:
        bentuk = str(tuple(lap.output.shape))
    except Exception:
        bentuk = "-"
    return {"lapisan": lap.name, "tipe": lap.__class__.__name__, "bentuk_keluaran": bentuk, "parameter": lap.count_params()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arsitektur", choices=config.ARSITEKTUR, default="efficientnetb0")
    ap.add_argument("--kelas", type=int, default=6)
    a = ap.parse_args()
    model, backbone = bangun_model(a.kelas, a.arsitektur)
    config.HASIL_DIR.mkdir(exist_ok=True)
    pd.DataFrame([baris(l) for l in model.layers]).to_csv(config.HASIL_DIR / f"arsitektur_{a.arsitektur}.csv", index=False)
    print(f"Total parameter model: {model.count_params():,}")
    if backbone is not None:
        pd.DataFrame([baris(l) for l in backbone.layers]).to_csv(
            config.HASIL_DIR / f"arsitektur_{a.arsitektur}_backbone.csv", index=False)
        print(f"Jumlah lapisan backbone: {len(backbone.layers)}")
        if a.arsitektur == "efficientnetb0":
            blok = {m.group(1) for l in backbone.layers if (m := re.match(r"(block\d+[a-z])_", l.name))}
            print(f"Jumlah blok MBConv pada EfficientNetB0: {len(blok)} (tiap blok: expand 1x1 -> depthwise -> squeeze-excite -> project 1x1)")
    print(f"Tersimpan di {config.HASIL_DIR}/arsitektur_{a.arsitektur}*.csv")


if __name__ == "__main__":
    main()
