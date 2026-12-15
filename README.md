# Sistem Prediksi Produksi Oksigen Tahunan Pohon Hutan UNESA

Proyek mata kuliah **Artificial Intelligence & Big Data** (S1 Teknik Elektro, Universitas Negeri Surabaya).
Sistem mengenali **25 spesies pohon dari foto** memakai deep learning (**CNN EfficientNet-B2 + Test-Time Augmentation**), lalu menghitung
**oksigen bersih per pohon per tahun** dengan persamaan alometrik dan mengalikannya dengan populasi pohon di Hutan UNESA.

> Tambahkan tangkapan layar dashboard di `docs/dashboard.png` lalu tampilkan di sini:
> `![Dashboard](docs/dashboard.png)`

## Fitur Utama
- **Identifikasi Spesies Berbasis Foto:** Prediksi spesies dari unggahan foto pohon menggunakan **EfficientNet-B2** (resolusi input 260×260 piksel) dengan *Test-Time Augmentation* (TTA horizontal flip), menampilkan 3 kandidat spesies teratas beserta tingkat keyakinannya.
- **Kalkulator Oksigen Alometrik:** Menghitung estimasi pertumbuhan biomassa dan produksi oksigen bersih ($O_2$) per tahun untuk satu pohon (dengan DBH kustom maupun tipikal), per spesies, maupun keseluruhan 971 pohon di Hutan UNESA beserta rincian rumus langkah demi langkah.
- **Dashboard Analitik Interaktif:** Menampilkan statistik total pohon (971 pohon dari 25 spesies terpilih), distribusi citra per spesies, galeri sampel latih, serta evaluasi model (akurasi uji, F1-score per spesies, kurva pembelajaran, dan *confusion matrix*).
- **Pipeline Data End-to-End:** Mencakup pembangunan tabel parameter spesies dari data survei Excel, pengunduhan citra multi-sumber (iNaturalist API + fallback otomatis GBIF API), prapemrosesan dengan penyaringan blur dan deduplikasi *perceptual hash* (`aHash`), pelatihan dua fase ramah CPU, serta pengujian batch foto lapangan.

## Hasil Evaluasi Model
| Model & Arsitektur | Konfigurasi Data & Pelatihan | Akurasi Uji | F1 Makro |
|---|---|---|---|
| CNN EfficientNet-B0 (baseline awal) | 250 foto/kelas, resolusi 224×224 | 64,90% | 65,10% |
| CNN EfficientNet-B0 (fine-tuning) | 500 foto/kelas (11.564 gambar bersih, 224×224) | 71,50% | 71,20% |
| **CNN EfficientNet-B2 (260×260 + TTA)** | **1 foto/observasi (iNat + GBIF) + WeightedRandomSampler + TrivialAugmentWide** | **77,17%** | **77,06%** |

**Detail Arsitektur & Pelatihan (`scripts/03_train.py`):**
- **Penanganan Ketimpangan Kelas:** Menggunakan `WeightedRandomSampler` untuk menyeimbangkan kelas dengan jumlah sampel terbatas (seperti *S07 Tabebuia roseoalba*) terhadap kelas mayoritas.
- **Augmentasi Data Latih:** `RandomResizedCrop(260, scale=(0.55, 1.0))`, `RandomHorizontalFlip(p=0.5)`, `TrivialAugmentWide()`, dan `RandomErasing(p=0.25)` dengan `CrossEntropyLoss(label_smoothing=0.1)`.
- **Strategi Pelatihan 2 Fase (CPU-Friendly `--bs 8`):**
  - *Fase 1 (5 epoch):* Melatih *classifier head* (`Dropout 0.45` + `Linear`) dengan `AdamW` (`lr=1e-3`).
  - *Fase 2 (20 epoch):* Membuka 3 blok fitur terakhir (`features[-3:]`) dengan `AdamW` (`lr=8e-5` pada fitur, `lr=3e-4` pada *classifier*) dan penjadwal *CosineAnnealingLR* (`val_acc` puncak mencapai **77,9%**).
- **Pembagian Data:** 70% latih, 15% validasi, 15% uji secara *stratified* dengan batasan **1 foto per observasi** untuk mencegah *data leakage*.

## Struktur Proyek
```text
app/
  app.py                 Server web Flask (endpoint /api/species, /api/dataset, /api/predict)
  templates/
    index.html           Halaman beranda, klasifikasi foto, tabel spesies, dataset, & evaluasi model
    kalkulator.html      Halaman kalkulator oksigen interaktif langkah demi langkah
scripts/
  00_build_tables.py     Konversi data survei Excel -> species_master.csv & species_selected.csv
  01_download_images.py  Unduh foto terbuka dari iNaturalist API + fallback otomatis GBIF API
  02_preprocess.py       Filter kualitas (blur & ukuran), deduplikasi aHash, resize, split 70/15/15
  03_train.py            Pelatihan EfficientNet-B2 dua fase + evaluasi TTA -> models/model.pt
  04_test_folder.py      Evaluasi batch pada folder foto lapangan baru -> models/hasil_uji_lapangan.csv
data/
  raw/                   Data survei mentah Pemetaan_Pohon_Hutan_Unesa.xlsx
  processed/             Tabel spesies olahan, atribusi lisensi, manifest, & statistik dataset
models/
  model.pt               Bobot model terlatih EfficientNet-B2
  class_names.json       Daftar urutan 25 kode spesies (S01–S25)
  metrics.json           Metrik akurasi uji, F1-score per kelas, & confusion matrix
  history.json           Riwayat loss dan akurasi per epoch