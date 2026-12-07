# P07 - Klasifikasi Sampah dari Gambar

Aplikasi klasifikasi foto sampah ke 6 kelas (**organik, plastik, kertas, logam, kaca, residu**)
dengan CNN transfer learning **EfficientNetB0** (pretrained ImageNet) dan antarmuka **Streamlit**.

## 1. Instalasi
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
GPU sangat disarankan (mis. Google Colab T4). Di CPU, pelatihan tetap bisa tetapi lambat.

## 2. Siapkan data
1. Unduh TrashNet (2.527 foto, GitHub `garythung/trashnet`, folder `dataset-resized`) -> struktur
   `cardboard/ glass/ metal/ paper/ plastic/ trash/`.
2. Kumpulkan **>= 200 foto per kelas** secara mandiri (konteks Indonesia) ke folder `data_lokal/`:
   ```
   data_lokal/kaca/  kertas/  logam/  organik/  plastik/  residu/
   ```
   Beri nama file `<nama>_<nomor>.jpg` (mis. `budi_001.jpg`). Variasikan latar, pencahayaan, jarak, dan sudut.
3. Buat manifest + pembagian 70/15/15 (foto hampir kembar dikelompokkan dengan dHash dan tidak dipisah antar subset):
   ```bash
   python prepare_data.py --trashnet dataset-resized --lokal data_lokal
   python prepare_data.py --trashnet dataset-resized --lokal data_lokal --orang-uji budi   # semua foto 'budi' jadi data uji
   ```

> **Catatan pemetaan kelas:** TrashNet tidak memiliki kelas organik. Folder `cardboard` + `paper` digabung
> menjadi `kertas`, dan `trash` menjadi `residu`. Seluruh data kelas `organik` berasal dari foto lokal.

Statistik deskriptif untuk laporan (distribusi kelas, ukuran/kecerahan gambar, statistik sebelum-sesudah preprocessing):
```bash
python statistik_data.py
```

## 3. Latih dan evaluasi
```bash
python train.py --mode baseline     # TrashNet saja (5 kelas)
python train.py --mode full         # TrashNet + foto lokal (6 kelas) -> model aplikasi

python evaluate.py --mode full                                # hasil utama (6 kelas)
python evaluate.py --mode baseline --sumber trashnet          # baseline pada data TrashNet
python evaluate.py --mode baseline --sumber lokal             # baseline pada foto lokal (domain shift)
python evaluate.py --mode full --sumber trashnet --lima-kelas
python evaluate.py --mode full --sumber lokal --lima-kelas    # pembanding adil untuk baseline
python bandingkan.py                                          # tabel ringkasan semua skenario
```
Keluaran di folder `hasil/`: kurva training, confusion matrix (angka dan ternormalisasi), laporan
precision/recall/F1 per kelas, pasangan kelas yang paling sering tertukar, dan contoh gambar yang salah prediksi.

## 3b. Program pembanding (opsional)
Model utama tetap **EfficientNetB0**. Pembanding memakai pembagian data, bobot kelas, augmentasi, dan hiperparameter yang sama.

| Model | Perintah latih | Keterangan |
|---|---|---|
| EfficientNetB0 (utama) | `python train.py --mode full` | transfer learning 2 tahap |
| MobileNetV2 | `python train.py --mode full --arsitektur mobilenetv2` | transfer learning, ringan |
| ResNet50V2 | `python train.py --mode full --arsitektur resnet50v2` | transfer learning, lebih berat |
| CNN dari nol | `python train.py --mode full --arsitektur cnn_scratch` | 4 blok Conv-BN-ReLU-MaxPool, tanpa pretrained |
| SVM (klasik) | `python train_klasik.py --mode full --model svm` | fitur histogram warna HSV + HOG sederhana |
| Random Forest (klasik) | `python train_klasik.py --mode full --model rf` | fitur yang sama dengan SVM |

Evaluasi model pembanding deep learning (SVM/RF sudah otomatis dievaluasi saat dilatih):
```bash
python evaluate.py --mode full --arsitektur mobilenetv2
python evaluate.py --mode full --arsitektur mobilenetv2 --sumber lokal --lima-kelas
python bandingkan.py                           # semua model: accuracy, macro-F1, parameter, ukuran, ms/gambar
python bandingkan.py --skenario lokal_5kelas   # hanya skenario tertentu
```
Catatan: tiap arsitektur butuh preprocessing yang sesuai. EfficientNetB0 menerima piksel 0-255 (normalisasi ada di dalam model), MobileNetV2/ResNet50V2 memakai penskalaan ke [-1, 1], dan CNN dari nol memakai 1/255; semuanya sudah ditangani di `train.py`.
Model pembanding muncul otomatis di pilihan model pada aplikasi Streamlit (`.keras`); model klasik (`.joblib`) hanya untuk perbandingan.

## 4. Jalankan aplikasi
```bash
streamlit run app.py                                   # lokal
streamlit run app.py --server.address 0.0.0.0          # dapat diakses dari HP di jaringan yang sama
```
Aplikasi punya lima tab: **Klasifikasi** (unggah/kamera), **Dataset** (jumlah train/validasi/uji, distribusi, statistik, foto hampir kembar), **Pelatihan** (kurva train vs validasi, selisih per epoch, indikator overfitting, perlakuan BatchNorm), **Evaluasi** (metrik, precision/recall/F1 per kelas, confusion matrix, pasangan kelas tertukar) dan **Perbandingan model** (baseline, model akhir, pembanding, selisih domain). Tab-tab itu membaca berkas di `hasil/` dan `data/manifest.csv`, jadi jalankan `prepare_data.py`, `train.py`, dan `evaluate.py` dulu, dan sertakan folder `hasil/` serta `data/manifest.csv` saat deploy.

Untuk akses publik, unggah repositori (termasuk `models/full.keras` dan `models/full_kelas.json`) ke GitHub
lalu deploy gratis di **Streamlit Community Cloud**.

## 5. Fitur program untuk pertanyaan pemahaman (sidang/presentasi)
| Topik | Fitur di program | Bukti/keluaran |
|---|---|---|
| Baseline | `train.py --mode baseline`; `bandingkan.py` menampilkan juga akurasi "tebak kelas terbanyak" | tabel `bandingkan.py` |
| Data leakage | `prepare_data.py`: MD5 + dHash (foto hampir kembar satu kelompok = satu subset), `--orang-uji`, verifikasi otomatis | `hasil/laporan_foto_hampir_kembar.csv`, pesan "Verifikasi kebocoran" |
| Overfitting | `train.py` menghitung akurasi latih **tanpa augmentasi**, selisih dengan validasi, dan memberi saran; opsi `--dropout`, `--unfreeze`, `--seed` | `hasil/<model>_history.json` (kunci `diagnosis`), kurva training |
| Metrik | accuracy, balanced accuracy, macro-F1, precision/recall per kelas, akurasi tebak mayoritas | `*_ringkasan.json`, `*_laporan_per_kelas.csv` |
| Compound scaling / MBConv | `info_model.py` mencetak jumlah blok MBConv dan tabel lapisan | `hasil/arsitektur_*.csv` |
| Fine-tuning bertahap & BatchNorm | `train.py` mencetak parameter terlatih tiap tahap dan memastikan BatchNorm terlatih = 0 (assert) | log pelatihan, `history.json` (kunci `trainable`) |
| Domain shift | `statistik_data.py` (kecerahan, std piksel tepi = keseragaman latar), `bandingkan.py` (selisih TrashNet - lokal) | `statistik_dataset.csv`, tabel selisih domain |
| Preprocessing sesuai model | `utils.py` dipakai bersama pelatihan dan aplikasi; `cek_preprocessing.py [--demo-salah]` | selisih piksel/probabilitas, efek normalisasi ganda |
| Pasangan kelas tertukar | `evaluate.py` membuat `*_pasangan_tertukar.csv`, `*_kesalahan_terarah.csv`, grid contoh pasangan teratas, dan `*_kesalahan_per_sumber.csv` | gambar `*_pasangan_<A>_<B>.png` |

## Keterbatasan yang perlu dilaporkan
- Foto hampir kembar sudah dikelompokkan (dHash), tetapi foto dari sesi/pengambil yang sama tetap bisa tersebar di train dan test; gunakan `--orang-uji` untuk uji ke pengambil foto baru.
- Kelas `residu` di TrashNet hanya 137 foto (dikompensasi `class_weight`).
- Aplikasi mengklasifikasikan **satu objek per foto**, bukan deteksi banyak objek.
