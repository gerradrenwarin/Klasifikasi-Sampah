"""Aplikasi web klasifikasi sampah (Streamlit).  Jalankan:  streamlit run app.py"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras

from utils import praproses_pil as praproses   # preprocessing identik dengan pelatihan

IMG_SIZE = (224, 224)
MODEL_DIR = Path("models")
HASIL_DIR = Path("hasil")
MANIFEST = Path("data") / "manifest.csv"
POLA_RINGKASAN = re.compile(r"^(?P<nama>.+)_(?P<sumber>semua|trashnet|lokal)_(?P<k>[56])kelas$")
NAMA_SUMBER = {"semua": "TrashNet + lokal", "trashnet": "TrashNet", "lokal": "Foto lokal"}
AMBANG_YAKIN = 0.60

PANDUAN = {
    "kaca": ("🍾", "Botol/pecahan kaca. Bilas bila perlu; bungkus pecahan agar aman, lalu setor ke bank sampah atau pengepul."),
    "kertas": ("📄", "Kertas dan kardus. Pastikan kering dan tidak berminyak; lipat/ratakan kardus, lalu setor untuk didaur ulang."),
    "logam": ("🥫", "Kaleng dan logam. Bilas sisa isi, ratakan bila memungkinkan, lalu setor ke pengepul logam."),
    "organik": ("🍃", "Sisa makanan/daun. Olah menjadi kompos atau biopori; jangan dicampur dengan sampah anorganik."),
    "plastik": ("🧴", "Botol/kemasan plastik. Kosongkan dan bilas, pisahkan dari residu, lalu setor ke bank sampah."),
    "residu": ("🗑️", "Sampah residu (tisu bekas, masker, popok, dll.) yang sulit didaur ulang. Buang ke tempat sampah residu."),
}


@st.cache_resource(show_spinner="Memuat model...")
def muat_model(nama):
    model = keras.models.load_model(MODEL_DIR / f"{nama}.keras")
    kelas = json.load(open(MODEL_DIR / f"{nama}_kelas.json"))
    return model, kelas



def baca_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def baca_csv(path, **kw):
    try:
        return pd.read_csv(path, **kw)
    except Exception:
        return None


def unduh(df, nama_file, label="Unduh CSV"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=nama_file, mime="text/csv", key=f"dl_{nama_file}")


def semua_ringkasan():
    """Semua hasil evaluasi: list (ringkasan, nama_model, sumber, jumlah_kelas)."""
    hasil = []
    for p in sorted(HASIL_DIR.glob("*_ringkasan.json")):
        r = baca_json(p)
        m = POLA_RINGKASAN.match(r["tag"]) if r else None
        if m:
            hasil.append((r, m["nama"], m["sumber"], int(m["k"])))
    return hasil


# ---------------------------------------------------------------- tab Dataset
def tampil_dataset():
    st.subheader("Dataset dan pembagian data")
    df = baca_csv(MANIFEST)
    if df is None:
        st.info("Belum ada `data/manifest.csv`. Jalankan `python prepare_data.py` dulu.")
        return
    jml = df.split.value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total gambar", f"{len(df):,}")
    c2.metric("Train", f"{jml.get('train', 0):,}")
    c3.metric("Validasi", f"{jml.get('val', 0):,}")
    c4.metric("Uji", f"{jml.get('test', 0):,}")
    st.caption("Pembagian berstrata per kelas dan sumber; foto hampir kembar dikelompokkan sehingga tidak terpisah antar subset.")

    kiri, kanan = st.columns(2)
    kiri.markdown("**Jumlah gambar per kelas dan sumber**")
    kiri.bar_chart(pd.crosstab(df.kelas, df.sumber))
    kanan.markdown("**Jumlah gambar per kelas dan subset**")
    kanan.bar_chart(pd.crosstab(df.kelas, df.split)[[c for c in ["train", "val", "test"] if c in df.split.unique()]])
    st.markdown("**Tabel kelas x sumber x subset**")
    tab = pd.crosstab([df.kelas, df.sumber], df.split, margins=True)
    st.dataframe(tab, use_container_width=True)

    if "orang" in df.columns and (df.sumber == "lokal").any():
        with st.expander("Foto lokal per pengambil foto dan subset"):
            lk = df[df.sumber == "lokal"]
            st.dataframe(pd.crosstab(lk.orang.fillna("-"), lk.split), use_container_width=True)

    stat = baca_csv(HASIL_DIR / "statistik_dataset.csv")
    if stat is not None:
        st.markdown("**Statistik deskriptif gambar mentah (per sumber)**")
        st.dataframe(stat, hide_index=True, use_container_width=True)
        st.caption("Bandingkan kecerahan dan 'keseragaman latar' antara TrashNet dan foto lokal: selisih besar = indikasi domain shift.")
        unduh(stat, "statistik_dataset.csv")
    pra = baca_csv(HASIL_DIR / "statistik_preprocessing.csv")
    if pra is not None:
        with st.expander("Statistik piksel pada tiap tahap preprocessing"):
            st.dataframe(pra, hide_index=True, use_container_width=True)
    kembar = baca_csv(HASIL_DIR / "laporan_foto_hampir_kembar.csv")
    if kembar is not None:
        with st.expander(f"Pencegahan kebocoran data: {kembar.grup.nunique() if len(kembar) else 0} kelompok foto hampir kembar"):
            st.caption("Setiap kelompok masuk ke satu subset yang sama (tidak terbelah antara train dan test).")
            st.dataframe(kembar.head(200), hide_index=True, use_container_width=True)


# ---------------------------------------------------------------- tab Pelatihan
def tampil_pelatihan(nama):
    st.subheader(f"Hasil pelatihan: {nama}")
    d = baca_json(HASIL_DIR / f"{nama}_history.json")
    if d is None:
        st.info(f"Belum ada `hasil/{nama}_history.json`. Latih model dulu dengan `python train.py`.")
        return
    hist = d["history"]
    n = len(hist["loss"])
    df = pd.DataFrame(hist)
    df.index = range(1, n + 1)
    df.index.name = "epoch"
    c1, c2, c3 = st.columns(3)
    c1.metric("Data latih / validasi", f"{d.get('n_train', '-')} / {d.get('n_val', '-')}")
    c2.metric("Epoch dijalankan", n)
    c3.metric("Durasi", f"{d['durasi_detik'] / 60:.1f} menit" if "durasi_detik" in d else "-")

    kiri, kanan = st.columns(2)
    kiri.markdown("**Akurasi: train vs validasi**")
    kiri.line_chart(df[["accuracy", "val_accuracy"]].rename(columns={"accuracy": "train", "val_accuracy": "validasi"}))
    kanan.markdown("**Loss: train vs validasi**")
    kanan.line_chart(df[["loss", "val_loss"]].rename(columns={"loss": "train", "val_loss": "validasi"}))
    t1 = d.get("tahap1_epoch", 0)
    st.caption(f"Total {n} epoch." + (f" Tahap 1 (backbone beku): epoch 1-{t1}; tahap 2 (fine-tuning): epoch {t1 + 1}-{n}." if t1 else " Satu tahap (tanpa pretrained).")
               + " Angka 'train' pada kurva dihitung saat augmentasi dan dropout aktif, sehingga cenderung lebih rendah dari akurasi latih sebenarnya.")

    st.markdown("**Selisih akurasi train - validasi per epoch**")
    st.line_chart(pd.DataFrame({"selisih (train - validasi)": df.accuracy - df.val_accuracy}))
    st.markdown("**Tabel per epoch**")
    st.dataframe(df.round(4), use_container_width=True)
    unduh(df.reset_index(), f"{nama}_riwayat_epoch.csv")

    st.markdown("**Indikator overfitting**")
    dg = d.get("diagnosis")
    if dg:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Akurasi latih (bersih)", f"{dg['akurasi_latih_bersih']:.3f}")
        c2.metric("Akurasi validasi", f"{dg['akurasi_validasi']:.3f}")
        c3.metric("Selisih", f"{dg['selisih']:.3f}")
        c4.metric("Epoch val_loss terbaik", f"{dg['epoch_val_loss_terbaik']} / {dg['total_epoch']}")
        level = dg["tingkat_overfitting"]
        pesan = f"Tingkat overfitting: **{level}**" + (" (val_loss naik saat train loss turun)" if dg.get("val_loss_naik_saat_train_turun") else "")
        {"TINGGI": st.error, "SEDANG": st.warning}.get(level, st.success)(pesan)
        st.caption("Ambang selisih: sedang >= 0,05; tinggi >= 0,10. Akurasi latih 'bersih' dihitung tanpa augmentasi dan dropout.")
        if dg.get("saran"):
            with st.expander("Saran penanganan"):
                for t in dg["saran"]:
                    st.markdown(f"- {t}")
    else:
        selisih = hist["accuracy"][-1] - hist["val_accuracy"][-1]
        st.info(f"Diagnosis lengkap belum tersedia. Selisih akurasi epoch terakhir (train - validasi, belum bersih): {selisih:.3f}.")

    tr = d.get("trainable")
    if tr:
        st.markdown("**Perlakuan lapisan (beku/dibuka)**")
        baris = [{"Tahap": k, "Parameter terlatih": v["parameter_terlatih"], "BatchNorm terlatih": v["batchnorm_terlatih"]} for k, v in tr.items()]
        st.dataframe(pd.DataFrame(baris), hide_index=True, use_container_width=True)
        st.caption("BatchNorm terlatih harus 0: lapisan BatchNorm tetap dibekukan saat fine-tuning agar statistik ImageNet tidak rusak.")
    cfg = [("seed", d.get("seed")), ("dropout", d.get("dropout")), ("lapisan dibuka (unfreeze)", d.get("unfreeze")), ("parameter", d.get("parameter"))]
    st.caption("Konfigurasi: " + " · ".join(f"{k} = {v:,}" if isinstance(v, int) and k == "parameter" else f"{k} = {v}" for k, v in cfg if v is not None))


# ---------------------------------------------------------------- tab Evaluasi
def tampil_evaluasi(nama):
    st.subheader(f"Hasil evaluasi pada data uji: {nama}")
    ring = [(r, s, k) for r, n, s, k in semua_ringkasan() if n == nama]
    if not ring:
        st.info(f"Belum ada hasil evaluasi untuk `{nama}`. Jalankan `python evaluate.py` dulu.")
        return
    tabel = pd.DataFrame([{"Skenario": r["tag"], "Data uji": NAMA_SUMBER[s], "Kelas": k, "N": r["n"], "Accuracy": r["accuracy"],
                           "Macro-F1": r["macro_f1"], "Balanced acc": r.get("balanced_accuracy"),
                           "Tebak mayoritas": r.get("akurasi_mayoritas")} for r, s, k in ring])
    st.dataframe(tabel, hide_index=True, use_container_width=True)
    unduh(tabel, f"{nama}_ringkasan_evaluasi.csv")
    st.caption("Bandingkan 'Accuracy' dengan 'Tebak mayoritas' (akurasi bila selalu menebak kelas terbanyak). "
               "Selisih Accuracy antara data TrashNet dan foto lokal menunjukkan besarnya domain shift.")
    pilih = st.selectbox("Rincian skenario", [r["tag"] for r, _, _ in ring], key=f"skenario_{nama}")
    r = next(r for r, _, _ in ring if r["tag"] == pilih)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{r['accuracy']:.3f}")
    c2.metric("Macro-F1", f"{r['macro_f1']:.3f}")
    c3.metric("Balanced accuracy", f"{r['balanced_accuracy']:.3f}" if r.get("balanced_accuracy") is not None else "-")
    c4.metric("Jumlah data uji", r["n"])

    lap = baca_csv(HASIL_DIR / f"{pilih}_laporan_per_kelas.csv", index_col=0)
    if lap is not None:
        st.markdown("**Precision, recall, F1-score per kelas**")
        st.dataframe(lap, use_container_width=True)
        unduh(lap.reset_index(), f"{pilih}_laporan_per_kelas.csv")
    kiri, kanan = st.columns(2)
    kiri.markdown("**F1-score per kelas**")
    kiri.bar_chart(pd.DataFrame({"F1": r["f1_per_kelas"]}))
    if r.get("recall_per_kelas"):
        kanan.markdown("**Recall per kelas**")
        kanan.bar_chart(pd.DataFrame({"recall": r["recall_per_kelas"]}))

    kiri, kanan = st.columns(2)
    for kol, akhiran, judul in [(kiri, "cm", "Confusion matrix"), (kanan, "cm_norm", "Confusion matrix (dinormalkan per kelas)")]:
        f = HASIL_DIR / f"{pilih}_{akhiran}.png"
        if f.exists():
            kol.image(str(f), caption=judul, use_container_width=True)

    pas = baca_csv(HASIL_DIR / f"{pilih}_pasangan_tertukar.csv")
    if pas is not None and len(pas):
        st.markdown("**Pasangan kelas yang paling sering tertukar**")
        st.dataframe(pas.head(10), hide_index=True, use_container_width=True)
        atas = pas.iloc[0]
        gambar_pasangan = HASIL_DIR / f"{pilih}_pasangan_{atas.kelas_a}_{atas.kelas_b}.png"
        if gambar_pasangan.exists():
            st.image(str(gambar_pasangan), caption=f"Contoh kesalahan pasangan teratas: {atas.kelas_a} dan {atas.kelas_b}", use_container_width=True)
    arah = baca_csv(HASIL_DIR / f"{pilih}_kesalahan_terarah.csv")
    if arah is not None and len(arah):
        with st.expander("Arah kesalahan (kelas benar -> prediksi)"):
            st.dataframe(arah.head(15), hide_index=True, use_container_width=True)
    per_sumber = baca_csv(HASIL_DIR / f"{pilih}_kesalahan_per_sumber.csv")
    if per_sumber is not None:
        with st.expander("Tingkat salah per kelas dan sumber foto (bukti domain shift)"):
            st.dataframe(per_sumber, hide_index=True, use_container_width=True)
    f = HASIL_DIR / f"{pilih}_contoh_salah.png"
    if f.exists():
        with st.expander("Contoh gambar yang salah diprediksi (keyakinan tertinggi)"):
            st.image(str(f), use_container_width=True)


# ---------------------------------------------------------------- tab Perbandingan
def tampil_perbandingan():
    st.subheader("Perbandingan model dan skenario")
    semua = semua_ringkasan()
    if not semua:
        st.info("Belum ada hasil evaluasi. Jalankan `python evaluate.py` atau `python train_klasik.py` dulu.")
        return
    tabel = pd.DataFrame([{"Model": n, "Data uji": NAMA_SUMBER[s], "Kelas": k, "N": r["n"], "Accuracy": r["accuracy"],
                           "Macro-F1": r["macro_f1"], "Balanced acc": r.get("balanced_accuracy"),
                           "Tebak mayoritas": r.get("akurasi_mayoritas"), "Parameter": r.get("parameter"),
                           "Ukuran (MB)": r.get("ukuran_mb"), "ms/gambar": r.get("ms_per_gambar")} for r, n, s, k in semua])
    pil = st.selectbox("Filter data uji", ["Semua"] + [f"{NAMA_SUMBER[s]} - {k} kelas" for s, k in sorted({(s, k) for _, _, s, k in semua})])
    if pil != "Semua":
        sumber = next(s for s, v in NAMA_SUMBER.items() if pil.startswith(v + " - "))
        tabel = tabel[(tabel["Data uji"] == NAMA_SUMBER[sumber]) & (tabel["Kelas"] == int(pil[-7]))]
    st.dataframe(tabel, hide_index=True, use_container_width=True)
    unduh(tabel, "perbandingan_model.csv")
    if pil != "Semua" and len(tabel):
        st.markdown("**Accuracy dan Macro-F1 per model**")
        st.bar_chart(tabel.set_index("Model")[["Accuracy", "Macro-F1"]])

    peta = {}
    for r, n, s, k in semua:
        if k == 5:
            peta.setdefault(n, {})[s] = r
    domain = [{"Model": n, "Acc TrashNet": d["trashnet"]["accuracy"], "Acc lokal": d["lokal"]["accuracy"],
               "Selisih acc": round(d["trashnet"]["accuracy"] - d["lokal"]["accuracy"], 4),
               "Selisih macro-F1": round(d["trashnet"]["macro_f1"] - d["lokal"]["macro_f1"], 4)}
              for n, d in peta.items() if "trashnet" in d and "lokal" in d]
    if domain:
        st.markdown("**Selisih domain (TrashNet - lokal, 5 kelas)**")
        st.dataframe(pd.DataFrame(domain), hide_index=True, use_container_width=True)
        st.caption("Selisih besar berarti model sulit digeneralisasi ke foto lokal. Bandingkan model baseline dengan model akhir "
                   "pada baris foto lokal (S2 vs S4) untuk melihat dampak penambahan data lokal.")

st.set_page_config(page_title="Klasifikasi Sampah", page_icon="♻️", layout="wide")
st.title("♻️ Klasifikasi Sampah dari Gambar")
st.caption("EfficientNetB0 (transfer learning) · 6 kelas: organik, plastik, kertas, logam, kaca, residu")

tersedia = sorted(p.stem for p in MODEL_DIR.glob("*.keras"))
dari_hasil = {p.name[: -len("_history.json")] for p in HASIL_DIR.glob("*_history.json")}
daftar = sorted(set(tersedia) | dari_hasil)
if not daftar:
    st.error("Belum ada model di folder `models/` maupun hasil di `hasil/`. Jalankan `python train.py --mode full` terlebih dahulu.")
    st.stop()

with st.sidebar:
    st.header("Pengaturan")
    pilihan = "full" if "full" in daftar else daftar[0]
    nama_model = st.selectbox("Model", daftar, index=daftar.index(pilihan),
                              help="'full' = TrashNet + foto lokal (6 kelas); 'baseline' = hanya TrashNet (5 kelas)")
    ambang_yakin = st.slider("Ambang keyakinan", 0.0, 1.0, AMBANG_YAKIN, 0.05, format="%.2f",
                             help="Prediksi hanya ditetapkan bila probabilitas tertinggi mencapai ambang ini; jika tidak, hasilnya 'tidak dapat dipastikan'.")
    st.markdown("**Tips foto:** satu objek per foto, objek memenuhi sebagian besar bingkai, "
                "latar polos, cahaya cukup.")

tab_klas, tab_data, tab_latih, tab_eval, tab_banding = st.tabs(
    ["🔍 Klasifikasi", "🗂️ Dataset", "📈 Pelatihan", "🧪 Evaluasi", "⚖️ Perbandingan model"])

with tab_klas:
    if nama_model not in tersedia:
        st.warning(f"Berkas model `models/{nama_model}.keras` tidak ditemukan, sehingga klasifikasi foto tidak tersedia untuk pilihan ini.")
    else:
        model, kelas = muat_model(nama_model)
        tab_unggah, tab_kamera = st.tabs(["📁 Unggah foto", "📷 Ambil dengan kamera"])
        with tab_unggah:
            berkas = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp"])
        with tab_kamera:
            foto = st.camera_input("Arahkan kamera ke sampah")

        sumber = berkas or foto
        if sumber is not None:
            gambar = Image.open(sumber)
            st.image(gambar, caption="Gambar masukan", use_container_width=True)
            with st.spinner("Mengklasifikasikan..."):
                prob = model.predict(praproses(gambar), verbose=0)[0]

            urut = np.argsort(prob)[::-1]
            top = kelas[urut[0]]
            ikon, saran = PANDUAN.get(top, ("", ""))
            if prob[urut[0]] >= ambang_yakin:
                st.subheader(f"{ikon} Prediksi: **{top.upper()}** ({prob[urut[0]]:.1%})")
                st.info(saran)
            else:
                st.subheader("❓ Tidak dapat dipastikan")
                st.warning(f"Keyakinan tertinggi model hanya {prob[urut[0]]:.1%} ({top}), di bawah ambang {ambang_yakin:.0%}, "
                           "sehingga prediksi tidak ditetapkan. Coba foto lebih dekat, latar lebih polos, atau cahaya lebih terang, "
                           "atau turunkan ambang keyakinan di sidebar.")

            st.markdown("**Probabilitas setiap kelas**")
            st.bar_chart(pd.DataFrame({"probabilitas": prob}, index=kelas))
            st.caption(f"Model: {nama_model}.keras · Top-3: " + ", ".join(f"{kelas[i]} {prob[i]:.1%}" for i in urut[:3]))
        else:
            st.info("Unggah foto atau ambil gambar dengan kamera untuk memulai.")

with tab_data:
    tampil_dataset()
with tab_latih:
    tampil_pelatihan(nama_model)
with tab_eval:
    tampil_evaluasi(nama_model)
with tab_banding:
    tampil_perbandingan()