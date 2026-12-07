import pandas as pd
from pathlib import Path

df = pd.read_csv("hasil/statistik_dataset.csv")
print("Nilai sumber di CSV:", list(df["sumber"].unique()))

kunci = df["sumber"].str.lower()
is_trash = kunci.str.contains("trash")
nama_trash = df.loc[is_trash, "sumber"].iloc[0]
lain = df.loc[~is_trash, "sumber"].unique()
if len(lain) != 1:
    raise SystemExit(f"Harus ada tepat 1 sumber non-TrashNet, ditemukan: {list(lain)}")
nama_lokal = lain[0]

def idr(x, d):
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
        f"TrashNet (n = {idr(n_t, 0)})": f"{idr(t['mean'],2)} ± {idr(t['std'],2)}",
        f"Lokal (n = {idr(n_l, 0)})": f"{idr(l['mean'],2)} ± {idr(l['std'],2)}",
        "Rentang lokal": f"{idr(l['min'],d)} – {idr(l['max'],d)}",
    })

out = pd.DataFrame(rows)
Path("hasil").mkdir(exist_ok=True)
out.to_csv("hasil/tabel_4_2.csv", index=False, encoding="utf-8-sig")
print(out.to_string(index=False))