# 🌳 Sistem Klasifikasi Jenis Pohon & Estimasi Produksi Oksigen Tahunan — Hutan Kampus UNESA

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B2-ee4c2c?logo=pytorch)
![Flask](https://img.shields.io/badge/Framework-Flask_Web_App-000000?logo=flask)
![Test Accuracy](https://img.shields.io/badge/Test_Accuracy_(TTA)-77.17%25-brightgreen)
![Macro F1](https://img.shields.io/badge/Macro_F1--Score-77.06%25-brightgreen)

Sistem berbasis *Deep Learning* (*Computer Vision*) dan pemodelan alometrik ekologis untuk **mengidentifikasi 25 spesies pohon dari citra foto lapangan** menggunakan arsitektur **CNN EfficientNet-B2 + Test-Time Augmentation (TTA)**, kemudian menghitung **estimasi biomassa, serapan karbon ($\Delta C$), dan produksi oksigen bersih tahunan ($O_2$)** pada tingkat individu pohon maupun keseluruhan populasi **971 pohon** di Hutan Kampus Universitas Negeri Surabaya (UNESA).

Proyek ini disusun untuk memenuhi tugas mata kuliah **Artificial Intelligence & Big Data** — Program Studi S1 Teknik Elektro, Universitas Negeri Surabaya.

---

## 📑 Daftar Isi
1. [Gambaran Umum & Arsitektur Sistem](#1-gambaran-umum--arsitektur-sistem)
2. [Fitur Aplikasi Web & Analitik](#2-fitur-aplikasi-web--analitik)
3. [Inventarisasi 25 Spesies & Parameter Biologis](#3-inventarisasi-25-spesies--parameter-biologis)
4. [Metodologi Data & Pelatihan Model](#4-metodologi-data--pelatihan-model)
5. [Hasil Evaluasi & Perbandingan Eksperimen](#5-hasil-evaluasi--perbandingan-eksperimen)
6. [Struktur Lengkap Direktori Proyek](#6-struktur-lengkap-direktori-proyek)
7. [Instalasi & Cara Menjalankan Sistem](#7-instalasi--cara-menjalankan-sistem)
8. [Spesifikasi REST API Backend (`app/app.py`)](#8-spesifikasi-rest-api-backend-appapppy)
9. [Formulasi Matematis Biomassa & Oksigen](#9-formulasi-matematis-biomassa--oksigen)
10. [Sumber Data, Lisensi & Keterbatasan](#10-sumber-data-lisensi--keterbatasan)
11. [Daftar Pustaka](#11-daftar-pustaka)

---

## 1. Gambaran Umum & Arsitektur Sistem

Pengukuran jasa ekosistem hutan kota secara konvensional memerlukan identifikasi botani manual di lapangan sebelum dilakukan perhitungan stok karbon dan produksi oksigen. Sistem ini mengotomatiskan seluruh proses tersebut dalam satu alur kerja terpadu:

- **Tahap 1 — Akuisisi & Prapemrosesan Data (`scripts/00` s.d. `02`):** Ekstraksi data survei Excel UNESA menjadi parameter alometrik 25 spesies, pengunduhan citra dari iNaturalist API + fallback otomatis GBIF API (1 foto per observasi), penyaringan citra blur & duplikat *aHash*, serta pembagian berstrata 70% Train / 15% Val / 15% Test.
- **Tahap 2 — Pelatihan & Inferensi Model (`scripts/03_train.py` & `app/app.py`):** Koreksi rotasi EXIF otomatis, resize 260×260 piksel, klasifikasi menggunakan **EfficientNet-B2** dengan *Test-Time Augmentation* (rata-rata logits citra asli + cermin horizontal), menghasilkan 3 kandidat spesies teratas beserta skor probabilitasnya.
- **Tahap 3 — Kalkulasi Alometrik & Stoikiometri:** Pengambilan parameter berat jenis kayu ($\rho$), DBH (survei atau input manual), dan riap diameter ($\Delta D$) untuk menghitung pertambahan biomassa ($\Delta \text{AGB}$ dan $\Delta B$), serapan karbon ($\Delta C$), serta produksi oksigen bersih ($O_2$) per pohon maupun seluruh populasi UNESA.

---

## 2. Fitur Aplikasi Web & Analitik

Aplikasi web dibangun menggunakan **Flask** dengan antarmuka responsif (*light/dark mode* otomatis) yang terdiri dari dua modul utama:

### A. Halaman Utama & Dashboard (`/` — `app/templates/index.html`)
- **Beranda (*Welcome View*):** Ringkasan sistem, total populasi vegetasi kampus (**971 pohon**), dan navigasi cepat ke modul prediksi maupun tabel spesies.
- **Tab Prediksi Spesies & Oksigen:**
  - Mendukung *drag-and-drop* atau unggah berkas citra pohon (daun, bunga, buah, batang, maupun tajuk).
  - Input **DBH (Diameter Setinggi Dada dalam cm)** opsional; jika dikosongkan, sistem otomatis menggunakan nilai DBH tipikal spesies hasil survei/literatur.
  - Mode **Hitung Manual Tanpa Model** untuk memilih spesies secara langsung dari daftar *dropdown* dan menghitung estimasi oksigennya.
  - Menampilkan *confidence ring*, 3 tebakan spesies teratas beserta bilah probabilitas, estimasi $\text{kg } O_2/\text{pohon/tahun}$, jumlah pohon spesies tersebut di Hutan UNESA, serta kontribusi totalnya.
- **Tab Spesies & $O_2$:** Tabel interaktif 25 spesies yang dapat diurutkan (*sortable*) berdasarkan nama lokal, produksi $O_2$ per pohon, jumlah populasi di UNESA, maupun total $O_2$ tahunan, lengkap dengan label sumber data DBH (`Survei` vs `Asumsi`).
- **Tab Dataset Latih:** Menampilkan total citra bersih, pembagian *split* (`train`/`val`/`test`), jumlah citra yang ditolak saat penyaringan (`rusak`, `kecil`, `blur`, `duplikat`), grafik batang distribusi citra per kelas, serta galeri contoh gambar latih tiap spesies.
- **Tab Evaluasi Model:** Menampilkan kartu ringkasan akurasi uji (**77,17%**) dan F1 makro (**77,06%**), grafik kurva pembelajaran (*train accuracy* vs *validation accuracy* lintas Fase 1 dan Fase 2), peringkat F1-Score seluruh 25 spesies, serta *heatmap* **Confusion Matrix** interaktif.

### B. Halaman Kalkulator Oksigen (`/kalkulator` — `app/templates/kalkulator.html`)
- Simulasi perhitungan oksigen untuk satu individu pohon, kombinasi beberapa pohon, maupun agregat seluruh populasi Hutan UNESA.
- Menampilkan substitusi angka ke dalam 5 tahap persamaan matematis secara transparan langkah demi langkah.

---

## 3. Inventarisasi 25 Spesies & Parameter Biologis

Data dasar berasal dari survei pemetaan vegetasi Hutan UNESA (`Pemetaan_Pohon_Hutan_Unesa.xlsx`), dipadukan dengan nilai berat jenis kayu ($\rho$) dari *Global Wood Density Database* (GWDD v1) dan laju pertumbuhan diameter ($\Delta D$) dari literatur kehutanan tropis:

| Kode | Nama Lokal | Nama Ilmiah | ID Excel Survei | $\rho$ ($\text{g/cm}^3$) | Sumber $\rho$ | DBH Tipikal ($\text{cm}$) | Sumber DBH | Riap $\Delta D$ ($\text{cm/th}$) | Sumber Riap |
|---|---|---|---|---|---|---|---|---|---|
| **S01** | Trembesi | *Samanea saman* | `HU-01-02` | 0,529 | GWDD v1 (spesies) | 44,6 | Survei UNESA | 2,00 | Estimasi kelas pertumbuhan |
| **S02** | Angsana | *Pterocarpus indicus* | `HU-01-08` | 0,551 | GWDD v1 (spesies) | 30,0 | Asumsi | 1,39 | Literatur ULM (rehabilitasi lahan) |
| **S03** | Mahoni | *Swietenia mahagoni* | `HU-02-13` | 0,582 | GWDD v1 (spesies) | 30,0 | Asumsi | 1,05 | Literatur UGM (hutan rakyat) |
| **S04** | Mangga | *Mangifera indica* | `HU-02-10` | 0,532 | GWDD v1 (spesies) | 25,0 | Asumsi | 0,80 | Estimasi kelas pertumbuhan |
| **S05** | Flamboyan | *Delonix regia* | `HU-01-01;HU-03-24` | 0,427 | GWDD v1 (spesies) | 35,0 | Asumsi | 1,50 | Estimasi kelas pertumbuhan |
| **S06** | Tabebuya Kuning | *Handroanthus chrysotrichus* | `HU-02-03` | 0,798 | GWDD v1 (spesies) | 18,5 | Survei UNESA | 1,00 | Estimasi kelas pertumbuhan |
| **S07** | Tabebuya Putih | *Tabebuia roseoalba* | `HU-02-23` | 0,640 | GWDD v1 (spesies) | 18,0 | Asumsi | 1,00 | Estimasi kelas pertumbuhan |
| **S08** | Akasia Daun Lebar | *Acacia auriculiformis* | `HU-01-22` | 0,626 | GWDD v1 (spesies) | 40,0 | Asumsi | 1,43 | Literatur UGM (*Acacia* sp.) |
| **S09** | Waru | *Hibiscus tiliaceus* | `HU-02-17` | 0,412 | GWDD v1 (genus) | 20,0 | Asumsi | 1,50 | Estimasi kelas pertumbuhan |
| **S10** | Bintaro | *Cerbera manghas* | `HU-02-01` | 0,357 | GWDD v1 (spesies) | 11,8 | Survei UNESA | 1,00 | Estimasi kelas pertumbuhan |
| **S11** | Sawo Hijau | *Chrysophyllum cainito* | `HU-01-14` | 0,743 | GWDD v1 (spesies) | 20,0 | Asumsi | 0,80 | Estimasi kelas pertumbuhan |
| **S12** | Kecrutan | *Spathodea campanulata* | `HU-01-19` | 0,345 | GWDD v1 (spesies) | 25,0 | Asumsi | 2,00 | Estimasi kelas pertumbuhan |
| **S13** | Kelengkeng | *Dimocarpus longan* | `HU-01-25` | 0,781 | GWDD v1 (spesies) | 15,0 | Asumsi | 0,60 | Estimasi kelas pertumbuhan |
| **S14** | Sengon | *Falcataria moluccana* | `HU-03-10` | 0,419 | GWDD v1 (genus) | 25,0 | Asumsi | 1,67 | Literatur UGM (hutan rakyat) |
| **S15** | Juwet | *Syzygium cumini* | `HU-04-01;HU-04-03` | 0,631 | GWDD v1 (spesies) | 26,8 | Survei UNESA | 1,00 | Estimasi kelas pertumbuhan |
| **S16** | Kepuh | *Sterculia foetida* | `HU-03-05;HU-04-07` | 0,488 | GWDD v1 (spesies) | 25,0 | Asumsi | 1,50 | Estimasi kelas pertumbuhan |
| **S17** | Putut | *Bruguiera gymnorhiza* | `HU-03-01` | 0,746 | GWDD v1 (spesies) | 12,0 | Asumsi | 0,50 | Estimasi kelas pertumbuhan |
| **S18** | Jati | *Tectona grandis* | `HU-01-06` | 0,568 | GWDD v1 (spesies) | 25,0 | Asumsi | 1,04 | Literatur UGM (hutan rakyat) |
| **S19** | Beringin | *Ficus benjamina* | `HU-02-07` | 0,487 | GWDD v1 (spesies) | 40,0 | Asumsi | 1,20 | Estimasi kelas pertumbuhan |
| **S20** | Kapuk Randu | *Ceiba pentandra* | `HU-04-04` | 0,309 | GWDD v1 (spesies) | 40,0 | Asumsi | 2,50 | Estimasi kelas pertumbuhan |
| **S21** | Glodokan Tiang | *Polyalthia longifolia* | `HU-02-02;HU-03-25` | 0,545 | GWDD v1 (genus) | 15,0 | Asumsi | 0,80 | Estimasi kelas pertumbuhan |
| **S22** | Pulai | *Alstonia scholaris* | `HU-02-08` | 0,382 | GWDD v1 (spesies) | 30,0 | Asumsi | 1,50 | Estimasi kelas pertumbuhan |
| **S23** | Tanjung | *Mimusops elengi* | `HU-02-12` | 0,794 | GWDD v1 (spesies) | 20,0 | Asumsi | 0,60 | Estimasi kelas pertumbuhan |
| **S24** | Kenanga | *Cananga odorata* | `HU-04-06` | 0,374 | GWDD v1 (spesies) | 25,0 | Asumsi | 1,20 | Estimasi kelas pertumbuhan |
| **S25** | Bisbul | *Diospyros blancoi* | `HU-03-15;HU-04-09` | 0,686 | GWDD v1 (genus) | 15,0 | Asumsi | 0,60 | Estimasi kelas pertumbuhan |

---

## 4. Metodologi Data & Pelatihan Model

### A. Akuisisi Citra Anti-Kebocoran Data (`scripts/01_download_images.py`)
- **Sumber Utama:** Mengunduh hingga 500 foto per kelas dari **iNaturalist API** (`quality_grade=research`) dengan lisensi terbuka Creative Commons (`cc0`, `cc-by`, `cc-by-sa`, `cc-by-nc`, `cc-by-nc-sa`).
- **Mekanisme Fallback GBIF API:** Untuk spesies dengan ketersediaan foto terbatas di iNaturalist (khususnya **S07 Tabebuya Putih** dengan sinonim *Tabebuia roseoalba* dan *Handroanthus roseoalbus*), skrip otomatis menarik gambar tambahan dari **GBIF Occurrence API** sambil mengecualikan `datasetKey` milik iNaturalist (`50c9509d-22c7-4a22-a47d-8c48425ef4a7`) agar tidak terjadi duplikasi lintas basis data.
- **Pencegahan *Data Leakage*:** Dibatasi ketat **maksimal 1 foto per observasi/spesimen** (`ob["photos"][:1]`), sehingga foto dari pohon atau lokasi yang sama tidak pernah terbagi ke dalam himpunan latih dan uji secara bersamaan.

### B. Pembersihan & Pembagian Dataset (`scripts/02_preprocess.py`)
1. Koreksi rotasi otomatis berdasarkan tag EXIF (`ImageOps.exif_transpose`) dan konversi ke ruang warna RGB.
2. Penyaringan otomatis terhadap berkas rusak, dimensi sisi terpendek `< 120 piksel`, dan citra buram/blur menggunakan varians gradien (`sharpness < 20.0`).
3. Deduplikasi citra identik/mirip menggunakan *Average Perceptual Hash* (`aHash` 8×8).
4. Pembagian *stratified* per spesies menjadi **70% Latih (Train)**, **15% Validasi (Val)**, dan **15% Uji (Test)** (`random_state=42`).

### C. Arsitektur CNN & Strategi Pelatihan (`scripts/03_train.py`)
- **Backbone:** `EfficientNet-B2` (*pretrained* ImageNet) dengan resolusi input **260×260 piksel** dan *classifier head* kustom (`Dropout(p=0.45)` + `Linear(1408, 25)`).
- **Penanganan Ketimpangan Kelas:** Menerapkan `WeightedRandomSampler` dengan bobot berbanding terbalik terhadap jumlah sampel kelas ($w_c = 1 / N_c$), memastikan kelas minoritas terlatih seimbang dengan kelas mayoritas.
- **Augmentasi & Regularisasi:**
  - `RandomResizedCrop(260, scale=(0.55, 1.0))`
  - `RandomHorizontalFlip(p=0.5)`
  - `TrivialAugmentWide()` (variasi rotasi, kontras, kecerahan, saturasi, dan ketajaman otomatis)
  - `RandomErasing(p=0.25)` (melatih ketahanan terhadap oklusi ranting/bayangan)
  - `CrossEntropyLoss(label_smoothing=0.1)`
- **Pelatihan Dua Fase (CPU-Friendly dengan `--bs 8`):**
  - **Fase 1 (5 Epoch — Classifier Warm-up):** Membekukan seluruh lapisan `net.features`, melatih `net.classifier` menggunakan `AdamW(lr=1e-3, weight_decay=1e-2)`.
  - **Fase 2 (20 Epoch — Partial Fine-Tuning):** Membuka 3 blok konvolusi terakhir (`net.features[-3:]`) dengan `AdamW` diferensial (`lr=8e-5` pada fitur, `lr=3e-4` pada *classifier*, `weight_decay=2e-2`) dan penjadwal `CosineAnnealingLR`.
- **Inferensi TTA (*Test-Time Augmentation*):** Pada tahap validasi, pengujian, dan produksi aplikasi web, probabilitas akhir dihitung dari rata-rata *logits* citra asli dan citra yang dicerminkan secara horizontal:
  $$\text{logits}_{\text{TTA}} = \frac{f(x) + f(\text{flip}_H(x))}{2}$$

---

## 5. Hasil Evaluasi & Perbandingan Eksperimen

| Iterasi Model | Arsitektur & Resolusi | Strategi Data & Pelatihan | Akurasi Validasi Puncak | Akurasi Uji (Test) | Macro F1-Score | Analisis Performa |
|---|---|---|---|---|---|---|
| **Baseline Awal** | EfficientNet-B0 (224×224) | 250 foto/kelas, standar | — | 64,90% | 65,10% | Kurang optimal mengenali tekstur daun halus & kelas minoritas |
| **Iterasi 2** | EfficientNet-B0 (224×224) | 500 foto/kelas, fine-tuning | — | 71,50% | 71,20% | Terjadi *overfitting* (*train_acc* jauh melampaui *val_acc*) |
| **Model Final** | **EfficientNet-B2 (260×260)** | **iNat + GBIF (1 foto/obs), `WeightedRandomSampler`, `TrivialAugmentWide`, `RandomErasing`, 2-Phase Fine-Tuning + TTA** | **77,90%** *(Fase 2 Ep 17)* | **77,17%** | **77,06%** | **Konvergen stabil tanpa *overfitting* (`train_acc` 80,2% vs `val_acc` 77,9% pada ep 17); seluruh 25 kelas seimbang** |

---

## 6. Struktur Lengkap Direktori Proyek

- **`app/`**
  - `app.py` — Server web Flask, pemuat model EfficientNet-B2 + TTA, & REST API
  - `templates/index.html` — Antarmuka utama: Beranda, Prediksi, Tabel Spesies, Dataset, & Evaluasi
  - `templates/kalkulator.html` — Antarmuka kalkulator oksigen alometrik interaktif
- **`scripts/`**
  - `00_build_tables.py` — Ekstraksi `Pemetaan_Pohon_Hutan_Unesa.xlsx` menjadi CSV spesies & parameter $O_2$
  - `01_download_images.py` — Pengunduh citra multi-API (iNaturalist + GBIF) & pencatat atribusi CC
  - `02_preprocess.py` — Validasi EXIF, filter blur, deduplikasi *aHash*, & pembagian 70/15/15
  - `03_train.py` — Pelatihan 2 fase EfficientNet-B2 + `WeightedRandomSampler` + evaluasi TTA
  - `04_test_folder.py` — Pengujian batch pada folder foto lapangan baru (`hasil_uji_lapangan.csv`)
- **`data/`**
  - `raw/Pemetaan_Pohon_Hutan_Unesa.xlsx` — Data mentah hasil survei vegetasi Hutan UNESA
  - `processed/species_master.csv` — Daftar seluruh jenis pohon hasil pembersihan sheet survei
  - `processed/species_selected.csv` — 25 spesies terpilih beserta parameter $\rho$, DBH, riap, & nilai $O_2$
  - `processed/attribution.csv` — Catatan lisensi dan kredit fotografer setiap berkas citra
  - `processed/manifest.csv` — Metadata seluruh citra bersih beserta pembagian *split*
  - `processed/dataset_stats.json` — Statistik jumlah citra per kelas, per *split*, dan alasan penolakan
- **`models/`**
  - `model.pt` — Bobot terlatih terbaik EfficientNet-B2 (`val_acc` 77,90%)
  - `class_names.json` — Pemetaan indeks output model ke kode spesies `S01`–`S25`
  - `metrics.json` — Laporan klasifikasi lengkap (*precision, recall, F1*) & *confusion matrix*
  - `history.json` — Riwayat `train_loss`, `train_acc`, `val_loss`, & `val_acc` tiap epoch
- **`.gitignore`** — Mengecualikan `.venv/`, `data/images_raw/`, dan `data/processed/images/`
- **`requirements.txt`** — Daftar paket dependensi Python
- **`README.md`** — Dokumentasi utama proyek

---

## 7. Instalasi & Cara Menjalankan Sistem

### Prasyarat Sistem
- **Python 3.10** atau lebih baru
- **RAM minimal 8 GB** (konfigurasi `--bs 8` dirancang khusus agar berjalan stabil pada CPU tanpa kendala *out-of-memory*)

### Langkah 1: Kloning Repositori & Instalasi Dependensi
```bash
git clone https://github.com/gigih23051-art/Prediksi-Oksigen-Hutan-Unesa.git
cd Prediksi-Oksigen-Hutan-Unesa

# Buat dan aktifkan virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell / CMD)
# source .venv/bin/activate       # Linux / macOS

# Instal pustaka yang diperlukan
pip install -r requirements.txt