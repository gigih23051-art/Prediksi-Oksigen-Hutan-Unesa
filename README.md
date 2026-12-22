# 🌳 Sistem Prediksi Jenis Pohon & Estimasi Produksi Oksigen Tahunan — Hutan Kampus UNESA

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B2-ee4c2c?logo=pytorch)
![Flask](https://img.shields.io/badge/Framework-Flask_Web_App-000000?logo=flask)
![SQLite](https://img.shields.io/badge/Database-SQLite_3-003B57?logo=sqlite)
![Test Accuracy](https://img.shields.io/badge/Test_Accuracy_(TTA)-77.85%25-brightgreen)
![Macro F1](https://img.shields.io/badge/Macro_F1--Score-77.89%25-brightgreen)

Sistem berbasis *Deep Learning* (*Computer Vision*) dan pemodelan alometrik ekologis untuk **mengidentifikasi 25 spesies pohon dari citra foto lapangan** menggunakan arsitektur **CNN EfficientNet-B2 + Test-Time Augmentation (TTA)**, kemudian menghitung **estimasi biomassa, serapan karbon ($\Delta C$), dan produksi oksigen bersih tahunan ($O_2$)** pada tingkat individu pohon maupun keseluruhan **496 pohon dari 25 spesies terpilih** (bagian dari populasi **971 pohon** di Hutan Kampus Universitas Negeri Surabaya / UNESA). Sistem ini juga dilengkapi **database lokal SQLite (`data/unesa.db`)** untuk menyimpan data master spesies, riwayat prediksi pengguna, serta log pencarian yang dapat diekspor langsung ke **Microsoft Excel (CSV)**.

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
8. [Database Lokal (SQLite) & Sistem Pelaporan Riwayat](#8-database-lokal-sqlite--sistem-pelaporan-riwayat)
9. [Spesifikasi REST API Backend (`app/app.py` & `app/db.py`)](#9-spesifikasi-rest-api-backend-appapppy--appdbpy)
10. [Formulasi Matematis Biomassa & Oksigen](#10-formulasi-matematis-biomassa--oksigen)
11. [Sumber Data, Lisensi & Keterbatasan](#11-sumber-data-lisensi--keterbatasan)
12. [Daftar Pustaka](#12-daftar-pustaka)

---

## 1. Gambaran Umum & Arsitektur Sistem

Pengukuran jasa ekosistem hutan kota secara konvensional memerlukan identifikasi botani manual di lapangan sebelum dilakukan perhitungan stok karbon dan produksi oksigen. Sistem ini mengotomatiskan seluruh proses tersebut dalam satu alur kerja terpadu:

- **Tahap 1 — Akuisisi & Prapemrosesan Data (`scripts/00` s.d. `02a`):** Ekstraksi data survei Excel UNESA menjadi parameter alometrik 25 spesies, pengunduhan citra dari iNaturalist API + fallback otomatis GBIF API (1 foto per observasi), penyaringan citra blur & duplikat *aHash*, pembersihan/karantina dataset (`02a_clean_dataset.py`), serta pembagian berstrata 70% Train / 15% Val / 15% Test.
- **Tahap 2 — Pelatihan & Inferensi Model (`scripts/03_train.py`, `03b_finetune_stage3.py` & `app/app.py`):** Koreksi rotasi EXIF otomatis, resize 260×260 piksel, klasifikasi menggunakan **EfficientNet-B2** dengan *Test-Time Augmentation* (rata-rata logits citra asli + cermin horizontal), menghasilkan 3 kandidat spesies teratas beserta skor probabilitasnya.
- **Tahap 3 — Kalkulasi Alometrik & Stoikiometri:** Pengambilan parameter berat jenis kayu ($\rho$), DBH (survei atau input manual), dan riap diameter ($\Delta D$) untuk menghitung pertambahan biomassa ($\Delta \text{AGB}$ dan $\Delta B$), serapan karbon ($\Delta C$), serta produksi oksigen bersih ($O_2$) per pohon maupun seluruh populasi UNESA.
- **Tahap 4 — Penyimpanan Database SQLite & Pelaporan (`scripts/05_init_db.py`, `app/db.py`):** Pencatatan otomatis setiap aktivitas prediksi (CNN maupun manual) dan kata kunci pencarian pengguna ke dalam database lokal **`data/unesa.db`**, lengkap dengan fitur unduh laporan riwayat ke format CSV (`utf-8-sig`, delimiter `;`) yang kompatibel langsung dengan Microsoft Excel.

---

## 2. Fitur Aplikasi Web & Analitik

Aplikasi web dibangun menggunakan **Flask** dengan antarmuka responsif (*light/dark mode* otomatis) yang terdiri dari dua modul utama:

### A. Halaman Utama & Dashboard (`/` — `app/templates/index.html`)
- **Beranda (*Welcome View*):** Ringkasan sistem, total populasi vegetasi kampus (**971 pohon**, dengan **496 pohon** tercover dalam 25 spesies model), dan navigasi cepat ke modul prediksi maupun tabel spesies.
- **Tab Prediksi Spesies & Oksigen:**
  - Mendukung *drag-and-drop* atau unggah berkas citra pohon (daun, bunga, buah, batang, maupun tajuk).
  - Input **DBH (Diameter Setinggi Dada dalam cm)** dan **Riap $\Delta D$ (cm/th)** opsional; jika dikosongkan, sistem otomatis menggunakan nilai default spesies hasil survei/literatur.
  - Mode **Hitung Manual Tanpa Model** untuk memilih spesies secara langsung dari daftar *dropdown* dan menghitung estimasi oksigennya.
  - Menampilkan *confidence ring*, 3 tebakan spesies teratas beserta bilah probabilitas, estimasi $\text{kg } O_2/\text{pohon/tahun}$, jumlah pohon spesies tersebut di Hutan UNESA, rincian perhitungan 6 langkah, serta kontribusi totalnya.
  - Setiap hasil prediksi (baik mode `cnn` maupun `manual`) otomatis dicatat ke tabel **`predictions`** di database SQLite.
- **Tab Spesies & $O_2$:**
  - Banner **Rekomendasi Top 3 Pohon** dengan produksi $O_2$ per pohon tertinggi.
  - Kartu interaktif 25 spesies lengkap dengan 3 contoh foto (dapat diklik untuk membuka modal detail & *zoom lightbox*) dan sumber parameter.
  - Tabel interaktif 25 spesies yang dapat diurutkan (*sortable*) berdasarkan nama lokal, kerapatan kayu, DBH, riap, produksi $O_2$ per pohon, jumlah populasi di UNESA, maupun total $O_2$ tahunan.
  - Kolom pencarian real-time dengan pencatatan otomatis ***debounce* 800 ms** ke tabel **`search_logs`** di database SQLite.
  - Tombol **Export Pencarian (Excel)** (`/api/export-search`) dan **Export Prediksi (Excel)** (`/api/export-predictions`) untuk mengunduh laporan riwayat dalam format `.csv` (`utf-8-sig`).
- **Tab Dataset Latih:** Menampilkan total citra bersih, pembagian *split* (`train`/`val`/`test`), jumlah citra yang ditolak saat penyaringan (`rusak`, `kecil`, `blur`, `duplikat`), grafik batang distribusi citra per kelas, serta galeri contoh gambar latih tiap spesies yang tampil dinamis. *(Catatan: pada repositori GitHub, folder gambar dikecualikan melalui `.gitignore` sehingga galeri lokal hanya muncul setelah data gambar tersedia.)*
- **Tab Evaluasi Model:** Menampilkan kartu ringkasan akurasi uji (**77,85%**) dan F1 makro (**77,89%**), grafik kurva pembelajaran (*train accuracy* vs *validation accuracy* lintas Fase 1 dan Fase 2), peringkat F1-Score seluruh 25 spesies, serta *heatmap* **Confusion Matrix** interaktif.

### B. Halaman Kalkulator Oksigen (`/kalkulator` — `app/templates/kalkulator.html`)
- Simulasi perhitungan oksigen untuk satu individu pohon, kombinasi beberapa pohon, maupun agregat seluruh populasi Hutan UNESA.
- Menampilkan substitusi angka ke dalam 5 tahap persamaan matematis secara transparan langkah demi langkah.

---

## 3. Inventarisasi 25 Spesies & Parameter Biologis

Data dasar berasal dari survei pemetaan vegetasi sheet **`Pohon Hutan Unesa`** (`Pemetaan_Pohon_Hutan_Unesa.xlsx`), dipadukan dengan nilai berat jenis kayu ($\rho$) dari *Global Wood Density Database* (GWDD v1) dan laju pertumbuhan diameter ($\Delta D$) dari literatur kehutanan tropis.

Total populasi 25 spesies terpilih: **496 pohon** | Total estimasi $O_2$: **42.040,5 kg/tahun** (dari keseluruhan **971 pohon** di sheet `Pohon Hutan Unesa`).

| Kode | Nama Lokal | Nama Ilmiah | ID Excel Survei | Jumlah Pohon | $\rho$ ($\text{g/cm}^3$) | DBH Tipikal ($\text{cm}$) | Sumber DBH | Riap $\Delta D$ ($\text{cm/th}$) | $O_2$/Pohon ($\text{kg/th}$) | Total $O_2$ ($\text{kg/th}$) |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| **S01** | Trembesi | *Samanea saman* | `HU-01-02` | 52 | 0,529 | 44,6 | Survei UNESA | 2,00 | 259,3 | 13.482,5 |
| **S02** | Angsana | *Pterocarpus indicus* | `HU-01-08` | 79 | 0,551 | 30,0 | Asumsi | 1,39 | 106,4 | 8.404,0 |
| **S03** | Mahoni | *Swietenia mahagoni* | `HU-02-13` | 14 | 0,582 | 30,0 | Asumsi | 1,05 | 84,1 | 1.177,3 |
| **S04** | Mangga | *Mangifera indica* | `HU-02-10` | 82 | 0,532 | 25,0 | Asumsi | 0,80 | 45,0 | 3.686,8 |
| **S05** | Flamboyan | *Delonix regia* | `HU-01-01;HU-03-24` | 32 | 0,427 | 35,0 | Asumsi | 1,50 | 111,5 | 3.567,1 |
| **S06** | Tabebuya Kuning | *Handroanthus chrysotrichus* | `HU-02-03` | 24 | 0,798 | 18,5 | Survei UNESA | 1,00 | 54,6 | 1.309,9 |
| **S07** | Tabebuya Putih | *Tabebuia heterophylla* | `HU-02-04` | 12 | 0,640 | 18,0 | Asumsi | 1,00 | 42,3 | 507,7 |
| **S08** | Akasia Daun Lebar | *Acacia auriculiformis* | `HU-01-22` | 14 | 0,626 | 40,0 | Asumsi | 1,43 | 185,9 | 2.603,2 |
| **S09** | Waru | *Hibiscus tiliaceus* | `HU-02-17` | 28 | 0,412 | 20,0 | Asumsi | 1,50 | 48,9 | 1.368,8 |
| **S10** | Bintaro | *Cerbera manghas* | `HU-02-01` | 24 | 0,357 | 11,8 | Survei UNESA | 1,00 | 13,0 | 313,1 |
| **S11** | Sawo Hijau | *Chrysophyllum cainito* | `HU-01-14` | 26 | 0,743 | 20,0 | Asumsi | 0,80 | 45,2 | 1.175,5 |
| **S12** | Kecrutan | *Spathodea campanulata* | `HU-01-19` | 12 | 0,345 | 25,0 | Asumsi | 2,00 | 76,2 | 914,5 |
| **S13** | Kelengkeng | *Dimocarpus longan* | `HU-01-25` | 14 | 0,781 | 15,0 | Asumsi | 0,60 | 23,3 | 325,8 |
| **S14** | Sengon | *Falcataria moluccana* | `HU-03-10` | 10 | 0,419 | 25,0 | Asumsi | 1,67 | 76,2 | 762,1 |
| **S15** | Juwet | *Syzygium cumini* | `HU-04-01;HU-04-03` | 7 | 0,631 | 26,8 | Survei UNESA | 1,00 | 73,7 | 516,1 |
| **S16** | Kepuh | *Sterculia foetida* | `HU-03-05;HU-04-07` | 6 | 0,488 | 25,0 | Asumsi | 1,50 | 79,1 | 474,3 |
| **S17** | Putut | *Bruguiera gymnorhiza* | `HU-03-01` | 35 | 0,746 | 12,0 | Asumsi | 0,50 | 13,3 | 465,8 |
| **S18** | Jati | *Tectona grandis* | `HU-01-06` | 2 | 0,568 | 25,0 | Asumsi | 1,04 | 62,7 | 125,5 |
| **S19** | Beringin | *Ficus benjamina* | `HU-02-07` | 1 | 0,487 | 40,0 | Asumsi | 1,20 | 121,6 | 121,6 |
| **S20** | Kapuk Randu | *Ceiba pentandra* | `HU-04-04` | 1 | 0,309 | 40,0 | Asumsi | 2,50 | 166,3 | 166,3 |
| **S21** | Glodokan Tiang | *Polyalthia longifolia* | `HU-02-02;HU-03-25` | 5 | 0,545 | 15,0 | Asumsi | 0,80 | 22,1 | 110,3 |
| **S22** | Pulai | *Alstonia scholaris* | `HU-02-08` | 1 | 0,382 | 30,0 | Asumsi | 1,50 | 80,5 | 80,5 |
| **S23** | Tanjung | *Mimusops elengi* | `HU-02-12` | 3 | 0,794 | 20,0 | Asumsi | 0,60 | 35,9 | 107,8 |
| **S24** | Kenanga | *Cananga odorata* | `HU-04-06` | 1 | 0,374 | 25,0 | Asumsi | 1,20 | 48,4 | 48,4 |
| **S25** | Bisbul | *Diospyros blancoi* | `HU-03-15;HU-04-09` | 11 | 0,686 | 15,0 | Asumsi | 0,60 | 20,5 | 225,6 |
| | **Total 25 Spesies** | | | **496** | | | | | | **42.040,5** |

---

## 4. Metodologi Data & Pelatihan Model

### A. Akuisisi Citra Anti-Kebocoran Data (`scripts/01_download_images.py`)
- **Sumber Utama:** Mengunduh hingga 500 foto per kelas dari **iNaturalist API** (`quality_grade=research`) dengan lisensi terbuka Creative Commons (`cc0`, `cc-by`, `cc-by-sa`, `cc-by-nc`, `cc-by-nc-sa`).
- **Mekanisme Fallback GBIF API:** Untuk spesies dengan ketersediaan foto terbatas di iNaturalist (khususnya **S07 Tabebuya Putih**), skrip otomatis menarik gambar tambahan dari **GBIF Occurrence API** sambil mengecualikan `datasetKey` milik iNaturalist (`50c9509d-22c7-4a22-a47d-8c48425ef4a7`) agar tidak terjadi duplikasi lintas basis data.
- **Pencegahan *Data Leakage*:** Dibatasi ketat **maksimal 1 foto per observasi/spesimen** (`ob["photos"][:1]`), sehingga foto dari pohon atau lokasi yang sama tidak pernah terbagi ke dalam himpunan latih dan uji secara bersamaan.

### B. Pembersihan, Karantina & Pembagian Dataset (`scripts/02_preprocess.py` & `02a_clean_dataset.py`)
1. Koreksi rotasi otomatis berdasarkan tag EXIF (`ImageOps.exif_transpose`) dan konversi ke ruang warna RGB.
2. Penyaringan otomatis terhadap berkas rusak, dimensi sisi terpendek `< 120 piksel`, dan citra buram/blur menggunakan varians gradien (`sharpness < 20.0`).
3. Deduplikasi citra identik/mirip menggunakan *Average Perceptual Hash* (`aHash` 8×8).
4. Pemisahan citra bermasalah ke folder karantina lokal (`data/images_quarantine/`, dikecualikan dari Git) dengan log lengkap di `data/processed/cleaning_report.csv`.
5. Pembagian *stratified* per spesies menjadi **70% Latih (Train)**, **15% Validasi (Val)**, dan **15% Uji (Test)** (`random_state=42`).

### C. Arsitektur CNN & Strategi Pelatihan (`scripts/03_train.py` & `03b_finetune_stage3.py`)
- **Backbone:** `EfficientNet-B2` (*pretrained* ImageNet) dengan resolusi input **260×260 piksel** dan *classifier head* kustom (`Dropout(p=0.45)` + `Linear(1408, 25)`).
- **Penanganan Ketimpangan Kelas:** Menerapkan `WeightedRandomSampler` dengan bobot berbanding terbalik terhadap jumlah sampel kelas ($w_c = 1 / N_c$), memastikan kelas minoritas terlatih seimbang dengan kelas mayoritas.
- **Augmentasi & Regularisasi:**
  - `RandomResizedCrop(260, scale=(0.55, 1.0))`
  - `RandomHorizontalFlip(p=0.5)`
  - `TrivialAugmentWide()` (variasi rotasi, kontras, kecerahan, saturasi, dan ketajaman otomatis)
  - `RandomErasing(p=0.25)` (melatih ketahanan terhadap oklusi ranting/bayangan)
  - `CrossEntropyLoss(label_smoothing=0.1)`
- **Pelatihan Bertahap (CPU-Friendly dengan `--bs 8`):**
  - **Fase 1 (5 Epoch — Classifier Warm-up):** Membekukan seluruh lapisan `net.features`, melatih `net.classifier` menggunakan `AdamW(lr=1e-3, weight_decay=1e-2)`.
  - **Fase 2 (20 Epoch — Partial Fine-Tuning):** Membuka 3 blok konvolusi terakhir (`net.features[-3:]`) dengan `AdamW` diferensial (`lr=8e-5` pada fitur, `lr=3e-4` pada *classifier*, `weight_decay=2e-2`) dan penjadwal `CosineAnnealingLR`.
  - **Tahap 3 (Opsional — `03b_finetune_stage3.py`):** *Fine-tuning* lanjutan pada dataset yang telah dibersihkan.
- **Inferensi TTA (*Test-Time Augmentation*):** Pada tahap validasi, pengujian, dan produksi aplikasi web, probabilitas akhir dihitung dari rata-rata *logits* citra asli dan citra yang dicerminkan secara horizontal:
  $$\text{logits}_{\text{TTA}} = \frac{f(x) + f(\text{flip}_H(x))}{2}$$

---

## 5. Hasil Evaluasi & Perbandingan Eksperimen

| Iterasi Model | Arsitektur & Resolusi | Strategi Data & Pelatihan | Akurasi Validasi Puncak | Akurasi Uji (Test) | Macro F1-Score | Analisis Performa |
|---|---|---|---|---|---|---|
| **Baseline Awal** | EfficientNet-B0 (224×224) | 250 foto/kelas, standar | — | 64,90% | 65,10% | Kurang optimal mengenali tekstur daun halus & kelas minoritas |
| **Iterasi 2** | EfficientNet-B0 (224×224) | 500 foto/kelas, fine-tuning | — | 71,50% | 71,20% | Terjadi *overfitting* (`train_acc` jauh melampaui `val_acc`) |
| **Model Final** | **EfficientNet-B2 (260×260)** | **iNat + GBIF (1 foto/obs), `WeightedRandomSampler`, `TrivialAugmentWide`, `RandomErasing`, 2-Phase Fine-Tuning + TTA** | **77,90%** *(Fase 2 Ep 17)* | **77,85%** | **77,89%** | **Konvergen stabil tanpa *overfitting* (`train_acc` 80,2% vs `val_acc` 77,9% pada ep 17); seluruh 25 kelas seimbang** |

### 📊 Detail Evaluasi Model Final (EfficientNet-B2 + TTA)

Evaluasi dilakukan pada **1.815 citra uji (*test set*)** yang mencakup 25 spesies pohon (`S01`–`S25`).

#### Ringkasan Metrik Utama
| Metrik | Nilai |
|---|---:|
| **Test Accuracy** | **77,85%** (1.413 / 1.815 benar) |
| **Macro Avg Precision** | **78,60%** |
| **Macro Avg Recall** | **77,87%** |
| **Macro Avg F1-Score** | **77,89%** |
| **Weighted Avg Precision** | **78,60%** |
| **Weighted Avg Recall** | **77,85%** |
| **Weighted Avg F1-Score** | **77,88%** |
| **Total Data Uji (*Support*)** | **1.815 citra** |

#### Visualisasi Hasil Pelatihan & Evaluasi
| Confusion Matrix | F1-Score per Spesies |
|---|---|
| ![Confusion Matrix](docs/confusion_matrix.png) | ![F1 per Spesies](docs/f1_per_species.png) |

![Kurva Pembelajaran CNN](docs/training_curve.png)

#### Rincian Performa per Spesies (`models/metrics.json`)
| Kode | Nama Lokal | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| **S01** | Trembesi | 0,63 | 0,63 | 0,63 | 71 |
| **S02** | Angsana | 0,70 | 0,63 | 0,66 | 73 |
| **S03** | Mahoni | 0,78 | 0,73 | 0,76 | 74 |
| **S04** | Mangga | 0,65 | 0,74 | 0,69 | 73 |
| **S05** | Flamboyan | 0,85 | 0,81 | 0,83 | 69 |
| **S06** | Tabebuya Kuning | 0,75 | 0,84 | 0,79 | 73 |
| **S07** | Tabebuya Putih | 0,84 | 0,81 | 0,83 | 70 |
| **S08** | Akasia Daun Lebar | 0,89 | 0,79 | 0,84 | 73 |
| **S09** | Waru | 0,93 | 0,85 | 0,89 | 74 |
| **S10** | Bintaro | 0,73 | 0,91 | 0,81 | 74 |
| **S11** | Sawo Hijau | 0,84 | 0,89 | 0,86 | 75 |
| **S12** | Kecrutan | 0,90 | 0,77 | 0,83 | 71 |
| **S13** | Kelengkeng | 0,91 | 0,58 | 0,71 | 73 |
| **S14** | Sengon | 0,75 | 0,85 | 0,80 | 67 |
| **S15** | Juwet | 0,61 | 0,64 | 0,62 | 75 |
| **S16** | Kepuh | 0,77 | 0,78 | 0,78 | 73 |
| **S17** | Putut | 0,84 | 0,93 | 0,88 | 73 |
| **S18** | Jati | 0,75 | 0,83 | 0,79 | 72 |
| **S19** | Beringin | 0,66 | 0,77 | 0,71 | 74 |
| **S20** | Kapuk Randu | 0,76 | 0,74 | 0,75 | 72 |
| **S21** | Glodokan Tiang | 0,86 | 0,88 | 0,87 | 72 |
| **S22** | Pulai | 0,80 | 0,78 | 0,79 | 73 |
| **S23** | Tanjung | 0,66 | 0,69 | 0,68 | 72 |
| **S24** | Kenanga | **1,00** | 0,86 | **0,93** | 74 |
| **S25** | Bisbul | 0,79 | 0,72 | 0,76 | 75 |

**Catatan Analisis:**
- **Kelas dengan performa tertinggi:** `S24` (Kenanga, F1 **0,93** dengan *precision* 100%), `S09` (Waru, F1 **0,89**), dan `S17` (Putut, F1 **0,88**).
- **Kelas yang paling sering tertukar:** `S15` (Juwet, F1 **0,62**), `S01` (Trembesi, F1 **0,63**), dan `S02` (Angsana, F1 **0,66**), umumnya karena kemiripan tekstur daun dan variasi sudut pengambilan foto lapangan.
- **Keseimbangan prediksi:** Selisih *Macro F1* (**77,89%**) dan *Weighted F1* (**77,88%**) hanya **0,01%**, menandakan performa model merata di seluruh 25 kelas uji.

---

## 6. Struktur Lengkap Direktori Proyek

- **`app/`**
  - `app.py` — Server web Flask, pemuat model EfficientNet-B2 + TTA, integrasi Blueprint `db_bp`, & REST API utama
  - `db.py` — Modul database SQLite terpisah (Blueprint `db_bp`, helper koneksi, `ensure_tables()`, `save_prediction_log()`, serta ekspor CSV/Excel)
  - `templates/index.html` — Antarmuka utama: Beranda, Prediksi, Tabel Spesies (dengan pencarian *debounce* & tombol Export Excel), Dataset, & Evaluasi
  - `templates/kalkulator.html` — Antarmuka kalkulator oksigen alometrik interaktif
- **`docs/`**
  - `confusion_matrix.png` — Visualisasi *Confusion Matrix* 25 spesies beserta angka prediksi per sel
  - `f1_per_species.png` — Grafik batang *F1-Score* seluruh 25 spesies
  - `training_curve.png` — Kurva akurasi pelatihan (*train* vs *val*) lintas epoch
- **`scripts/`**
  - `00_build_tables.py` — Ekstraksi `Pemetaan_Pohon_Hutan_Unesa.xlsx` menjadi CSV spesies & parameter $O_2$
  - `01_download_images.py` — Pengunduh citra multi-API (iNaturalist + GBIF) & pencatat atribusi CC
  - `02_preprocess.py` — Validasi EXIF, filter blur, deduplikasi *aHash*, & pembagian 70/15/15
  - `02a_clean_dataset.py` — Pembersihan lanjutan & pemindahan citra bermasalah ke folder karantina
  - `03_train.py` — Pelatihan 2 fase EfficientNet-B2 + `WeightedRandomSampler` + evaluasi TTA
  - `03b_finetune_stage3.py` — Skrip *fine-tuning* lanjutan (tahap 3)
  - `04_test_folder.py` — Pengujian batch pada folder foto lapangan baru (`hasil_uji_lapangan.csv`)
  - `05_init_db.py` — Skrip inisialisasi database SQLite (`data/unesa.db`) dan impor otomatis 25 spesies dari `species_selected.csv`
  - `make_eval_plots.py` — Skrip pembuat grafik evaluasi model ke folder `docs/`
- **`data/`**
  - `unesa.db` — File database lokal **SQLite** (otomatis dibuat oleh `scripts/05_init_db.py` atau saat server pertama kali dijalankan)
  - `raw/Pemetaan_Pohon_Hutan_Unesa.xlsx` — Data mentah hasil survei vegetasi Hutan UNESA
  - `processed/species_master.csv` — Daftar seluruh jenis pohon hasil pembersihan sheet `Pohon Hutan Unesa`
  - `processed/species_selected.csv` — 25 spesies terpilih beserta parameter $\rho$, DBH, riap, jumlah pohon, & nilai $O_2$
  - `processed/attribution.csv` — Catatan lisensi dan kredit fotografer setiap berkas citra
  - `processed/manifest.csv` — Metadata seluruh citra bersih beserta pembagian *split*
  - `processed/cleaning_report.csv` — Laporan hasil pembersihan dan karantina dataset
  - `processed/dataset_stats.json` — Statistik jumlah citra per kelas, per *split*, dan alasan penolakan
- **`models/`**
  - `model.pt` — Bobot terlatih terbaik EfficientNet-B2 (`val_acc` 77,90%)
  - `class_names.json` — Pemetaan indeks output model ke kode spesies `S01`–`S25`
  - `metrics.json` — Laporan klasifikasi lengkap (*precision, recall, F1*) & *confusion matrix*
  - `history.json` — Riwayat `train_loss`, `train_acc`, `val_loss`, & `val_acc` tiap epoch
- **`.gitignore`** — Mengecualikan `venv/`/`.venv/`, `data/images_raw/`, `data/processed/images/`, dan `data/images_quarantine/`
- **`requirements.txt`** — Daftar paket dependensi Python
- **`README.md`** — Dokumentasi utama proyek

---

## 7. Instalasi & Cara Menjalankan Sistem

### Prasyarat Sistem
- **Python 3.10** atau lebih baru
- **RAM minimal 8 GB** (konfigurasi `--bs 8` dirancang khusus agar berjalan stabil pada CPU tanpa kendala *out-of-memory*)

### Langkah 1: Kloning Repositori & Instalasi Dependensi
```bash
git clone [https://github.com/gigih23051-art/Prediksi-Oksigen-Hutan-Unesa.git](https://github.com/gigih23051-art/Prediksi-Oksigen-Hutan-Unesa.git)
cd Prediksi-Oksigen-Hutan-Unesa

# Buat dan aktifkan virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell / CMD)
# source .venv/bin/activate       # Linux / macOS

# Instal pustaka yang diperlukan
pip install -r requirements.txt
```

### Langkah 2: Inisialisasi Database SQLite (`data/unesa.db`)
Jalankan skrip ini untuk membuat file database lokal sekaligus mengimpor data master 25 spesies dari `species_selected.csv` (aman dijalankan berulang kali):
```bash
python scripts/05_init_db.py
```

### Langkah 3: Menjalankan Pipeline Data & Pelatihan (Opsional jika melatih ulang)
```bash
# 1. Bangun tabel spesies dan parameter alometrik dari file Excel survei
python scripts/00_build_tables.py

# 2. Unduh citra dari iNaturalist & GBIF (maksimal 500 foto per spesies)
python scripts/01_download_images.py --per-class 500

# 3. Bersihkan gambar rusak/blur/duplikat dan bagi menjadi train/val/test (70/15/15)
python scripts/02_preprocess.py

# 4. (Opsional) Pembersihan lanjutan dataset ke folder karantina
python scripts/02a_clean_dataset.py

# 5. Latih model EfficientNet-B2 (5 epoch Fase 1 + 20 epoch Fase 2, batch size 8)
python scripts/03_train.py --epochs1 5 --epochs2 20 --bs 8

# 6. (Opsional) Fine-tuning lanjutan tahap 3 pada dataset yang telah dibersihkan
python scripts/03b_finetune_stage3.py
```

### Opsi Alternatif: Melatih Model Menggunakan Dataset Sendiri (Tanpa iNaturalist & GBIF)
Jika ingin menggunakan foto lapangan atau dataset internal sendiri tanpa mengunduh dari API terbuka iNaturalist maupun GBIF, **lewati skrip `scripts/01_download_images.py`** dan ikuti langkah berikut:

1. **Siapkan struktur folder gambar mentah** di dalam `data/images_raw/`, dengan nama sub-folder sesuai kode spesies pada `data/processed/species_selected.csv` (`S01`–`S25`):
   ```text
   data/images_raw/
   ├── S01/
   │   ├── foto_01.jpg
   │   └── foto_02.jpg
   ├── S02/
   │   └── foto_01.jpg
   └── ...
   ```
   *(Catatan: Jika menggunakan jenis pohon atau jumlah kelas yang berbeda, perbarui terlebih dahulu `data/processed/species_selected.csv` — atau file Excel sumber pada `scripts/00_build_tables.py` — beserta parameter kerapatan kayu `rho`, `DBH`, dan riap `ΔD`.)*

2. **Jalankan prapemrosesan dataset** (koreksi rotasi EXIF, penyaringan citra rusak/kecil/blur, deduplikasi aHash, dan pembagian otomatis 70% Train / 15% Val / 15% Test):
   ```bash
   python scripts/02_preprocess.py
   ```
   *(Opsional: jalankan `python scripts/02a_clean_dataset.py` untuk memisahkan citra bermasalah ke folder karantina.)*

3. **Latih ulang model EfficientNet-B2:**
   ```bash
   python scripts/03_train.py --epochs1 5 --epochs2 20 --bs 8
   ```
   Bobot model terbaru, daftar kelas, metrik evaluasi, dan riwayat pelatihan akan otomatis diperbarui di folder `models/` (`model.pt`, `class_names.json`, `metrics.json`, dan `history.json`).

4. **Jalankan aplikasi web** untuk memakai model hasil pelatihan sendiri:
   ```bash
   python app/app.py
   ```

### Langkah 4: Menjalankan Aplikasi Web Lokal
```bash
python app/app.py
```
Buka peramban dan kunjungi:
- **Halaman Utama & Dashboard:** `http://127.0.0.1:5000`
- **Kalkulator Oksigen Alometrik:** `http://127.0.0.1:5000/kalkulator`

*(Catatan: Untuk deployment ke server publik/produksi, jalankan aplikasi menggunakan server WSGI seperti Gunicorn daripada server pengembangan bawaan Flask.)*

### Langkah 5: Pengujian Batch Foto Lapangan Baru
Susun foto lapangan ke dalam sub-folder berdasarkan kode spesies (contoh: `data/uji_lapangan/S01/foto1.jpg`, `data/uji_lapangan/S06/foto2.jpg`), lalu jalankan:
```bash
python scripts/04_test_folder.py --dir data/uji_lapangan
```
Ringkasan akurasi per spesies dan daftar foto yang salah tebak akan ditampilkan di terminal serta disimpan ke `models/hasil_uji_lapangan.csv`.

---

## 8. Database Lokal (SQLite) & Sistem Pelaporan Riwayat

Sistem ini menggunakan **SQLite 3** (melalui pustaka bawaan Python `sqlite3`) dengan satu file database lokal yang tersimpan di **`data/unesa.db`**. Pemilihan SQLite memungkinkan aplikasi tetap ringan, portabel (*zero-configuration*), tidak membutuhkan server database terpisah (seperti MySQL/XAMPP), dan mudah dipindahkan bersama folder proyek.

### A. Alur Kerja Database & Pelaporan (End-to-End)
```text
[1] Inisialisasi Awal
    data/processed/species_selected.csv
        └──> python scripts/05_init_db.py ──> data/unesa.db (3 tabel aktif)

[2] Pencatatan Otomatis Saat Aplikasi Berjalan (app/app.py + app/db.py)
    ├──> User unggah foto / hitung manual (POST /api/predict)
    │         └──> save_prediction_log() [try/except] ──> tabel `predictions`
    └──> User ketik kata kunci di tab Spesies & O2
              └──> logSearchDebounced() [jeda 800 ms, min. 2 huruf]
                        └──> POST /api/log-search ──> tabel `search_logs`

[3] Pembuatan Laporan & Inspeksi Data
    ├──> GET /api/export-predictions ──> riwayat_prediksi_unesa.csv (Excel)
    ├──> GET /api/export-search      ──> riwayat_pencarian_unesa.csv (Excel)
    ├──> GET /api/history            ──> JSON (100 riwayat prediksi terbaru)
    ├──> VS Code (SQLite Viewer)     ──> Lihat tabel langsung di data/unesa.db
    └──> Terminal PowerShell / CMD   ──> Query langsung via Python `sqlite3`
```

### B. Skema Lengkap & Definisi SQL 3 Tabel di `data/unesa.db`

#### 1. Tabel `species` (Master Data 25 Spesies)
Menyimpan data referensi seluruh spesies beserta parameter alometrik hasil impor dari `data/processed/species_selected.csv` (`INSERT OR REPLACE`).

```sql
CREATE TABLE IF NOT EXISTS species (
    kode TEXT PRIMARY KEY,
    nama_lokal TEXT NOT NULL,
    nama_ilmiah TEXT NOT NULL,
    rho_g_cm3 REAL,
    dbh_tipikal_cm REAL,
    tambah_dbh_cm_th REAL,
    o2_kg_per_pohon_th REAL,
    jumlah_pohon_unesa INTEGER,
    o2_total_kg_th REAL
);
```

| Nama Kolom | Tipe Data | Keterangan |
|---|---|---|
| `kode` | `TEXT PRIMARY KEY` | Kode unik spesies (`S01`–`S25`) |
| `nama_lokal` | `TEXT NOT NULL` | Nama lokal pohon (contoh: Trembesi, Angsana) |
| `nama_ilmiah` | `TEXT NOT NULL` | Nama ilmiah / latin spesies |
| `rho_g_cm3` | `REAL` | Berat jenis kayu ($\text{g/cm}^3$) |
| `dbh_tipikal_cm` | `REAL` | Diameter batang tipikal setinggi dada ($\text{cm}$) |
| `tambah_dbh_cm_th` | `REAL` | Riap pertumbuhan diameter tahunan ($\text{cm/th}$) |
| `o2_kg_per_pohon_th` | `REAL` | Estimasi produksi $O_2$ per pohon ($\text{kg/th}$) |
| `jumlah_pohon_unesa` | `INTEGER` | Jumlah populasi spesies di Hutan UNESA |
| `o2_total_kg_th` | `REAL` | Total produksi $O_2$ spesies di Hutan UNESA ($\text{kg/th}$) |

#### 2. Tabel `predictions` (Riwayat Prediksi CNN & Hitung Manual)
Mencatat secara otomatis setiap percobaan prediksi foto maupun kalkulasi manual dari endpoint `POST /api/predict`.

```sql
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    mode TEXT NOT NULL,
    kode_spesies TEXT NOT NULL,
    confidence REAL,
    dbh_cm REAL,
    riap_cm_th REAL,
    o2_kg_th REAL
);
```

| Nama Kolom | Tipe Data | Keterangan |
|---|---|---|
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | ID unik riwayat prediksi |
| `created_at` | `TIMESTAMP DEFAULT CURRENT_TIMESTAMP` | Waktu pencatatan dalam format **UTC** |
| `mode` | `TEXT NOT NULL` | Mode inferensi (`cnn` atau `manual`) |
| `kode_spesies` | `TEXT NOT NULL` | Kode spesies hasil prediksi/pilihan (`S01`–`S25`) |
| `confidence` | `REAL` | Skor probabilitas / *confidence* TTA (`0.0`–`1.0`) |
| `dbh_cm` | `REAL` | Nilai DBH yang digunakan saat perhitungan ($\text{cm}$) |
| `riap_cm_th` | `REAL` | Nilai riap $\Delta D$ yang digunakan ($\text{cm/th}$) |
| `o2_kg_th` | `REAL` | Hasil estimasi produksi $O_2$ bersih ($\text{kg/pohon/th}$) |

#### 3. Tabel `search_logs` (Riwayat Pencarian Spesies)
Mencatat kata kunci pencarian pengguna dari kotak pencarian `#spSearch` pada tab **Spesies & $O_2$**. Pengiriman dibatasi dengan mekanisme *debounce* **800 ms** dan minimal **2 karakter** agar database tidak dipenuhi potongan huruf saat pengguna masih mengetik.

```sql
CREATE TABLE IF NOT EXISTS search_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    keyword TEXT NOT NULL,
    jumlah_hasil INTEGER DEFAULT 0
);
```

| Nama Kolom | Tipe Data | Keterangan |
|---|---|---|
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | ID unik log pencarian |
| `created_at` | `TIMESTAMP DEFAULT CURRENT_TIMESTAMP` | Waktu pencarian dalam format **UTC** |
| `keyword` | `TEXT NOT NULL` | Kata kunci yang dicari pengguna |
| `jumlah_hasil` | `INTEGER DEFAULT 0` | Jumlah spesies yang cocok dengan kata kunci |

### C. Desain Modular & Keamanan Error (`app/db.py`)
- **Flask Blueprint (`db_bp`):** Seluruh endpoint database dan ekspor CSV dipisahkan ke `app/db.py` agar `app/app.py` tetap ringkas dan tidak mengganggu kode inferensi CNN.
- **Auto-Initialization (`ensure_tables()`):** Dipanggil otomatis saat server Flask dinyalakan sehingga tabel `predictions` dan `search_logs` selalu tersedia meskipun `scripts/05_init_db.py` belum sempat dijalankan.
- **Fault-Tolerant Logging (`save_prediction_log()`):** Seluruh operasi tulis database dibungkus `try/except`, sehingga apabila terjadi gangguan database, fitur prediksi utama tetap berjalan normal tanpa *crash*.

### D. Format Laporan Excel (CSV `utf-8-sig`)
Kedua endpoint ekspor menambahkan karakter **BOM `utf-8-sig` (`\ufeff`)** dan menggunakan **delimiter titik koma (`;`)** sehingga saat dibuka di Microsoft Excel (terutama pengaturan regional Indonesia/Eropa), seluruh kolom langsung terpisah rapi dan karakter simbol terbaca dengan benar.

1. **`riwayat_pencarian_unesa.csv`** (dari `GET /api/export-search`):
   - Header: `ID;Waktu (UTC);Kata Kunci Pencarian;Jumlah Spesies Ditemukan`
   - Urutan: Terbaru di atas (`ORDER BY created_at DESC`).
2. **`riwayat_prediksi_unesa.csv`** (dari `GET /api/export-predictions`):
   - Header: `ID;Waktu (UTC);Mode;Kode Spesies;Confidence;DBH (cm);Riap (cm/th);O2 (kg/th)`
   - Urutan: Terbaru di atas (`ORDER BY created_at DESC`).

*(Catatan: `CURRENT_TIMESTAMP` SQLite menggunakan zona waktu **UTC**. Untuk konversi ke **WIB**, tambahkan **+7 jam**. Contoh: `07:11:38 UTC` = `14:11:38 WIB`.)*

### E. Cara Mengecek Isi Database & Riwayat
1. **Langsung di VS Code (Tampilan Spreadsheet):**
   - Install ekstensi **SQLite Viewer** dari tab Extensions (`Ctrl + Shift + X`).
   - Klik file **`data/unesa.db`** di Explorer VS Code lalu pilih tabel `species`, `predictions`, atau `search_logs`.
2. **Unduh Laporan Excel (CSV) dari Dashboard Web:**
   - Buka tab **Spesies & $O_2$**, lalu klik **Export Pencarian (Excel)** atau **Export Prediksi (Excel)**.
3. **Lihat Langsung di Browser (JSON tanpa download):**
   - Kunjungi `http://127.0.0.1:5000/api/history` untuk melihat hingga 100 riwayat prediksi terbaru.
4. **Aplikasi Desktop DB Browser for SQLite (Opsional):**
   - Buka software **DB Browser for SQLite**, pilih **Open Database**, lalu arahkan ke `data/unesa.db`.
5. **Cek Cepat via Terminal PowerShell / CMD:**
```powershell
# Cek 20 riwayat prediksi terbaru
python -c "import sqlite3; c=sqlite3.connect('data/unesa.db'); [print(r) for r in c.execute('SELECT * FROM predictions ORDER BY id DESC LIMIT 20').fetchall()]"

# Cek 20 riwayat pencarian terbaru
python -c "import sqlite3; c=sqlite3.connect('data/unesa.db'); [print(r) for r in c.execute('SELECT * FROM search_logs ORDER BY id DESC LIMIT 20').fetchall()]"

# Cek jumlah baris di ketiga tabel
python -c "import sqlite3; c=sqlite3.connect('data/unesa.db'); print({t: c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ('species','predictions','search_logs')})"
```

### F. Pemecahan Masalah (Troubleshooting) Database
- **`ModuleNotFoundError: No module named 'db'`:** Pastikan file `db.py` berada di dalam folder `app/` (sejajar dengan `app.py`), bukan di folder luar atau berekstensi `db.py.txt`. Jalankan server dari root proyek (`python app/app.py`) atau dari dalam folder `app/` (`cd app && python app.py`).
- **File `riwayat_pencarian_unesa.csv` hanya berisi baris header:** Buka tab **Spesies & $O_2$**, ketik minimal 2 huruf nama pohon (contoh: `Kenanga`), tunggu ±1 detik agar *debounce* 800 ms selesai mengirim data ke `/api/log-search`, lalu klik ulang tombol **Export Pencarian (Excel)**.
- **Reset riwayat tanpa menghapus master spesies:** Jalankan `python -c "import sqlite3; c=sqlite3.connect('data/unesa.db'); c.execute('DELETE FROM predictions'); c.execute('DELETE FROM search_logs'); c.commit(); c.close()"` (atau backup cukup dengan menyalin file `data/unesa.db`).

---

## 9. Spesifikasi REST API Backend (`app/app.py` & `app/db.py`)

| Method | Endpoint | Parameter Input | Format Respon & Kegunaan |
|---|---|---|---|
| `GET` | `/api/species` | — | JSON array berisi 25 objek spesies lengkap dengan `kode`, `nama_lokal`, `nama_ilmiah`, `rho_g_cm3`, `dbh_tipikal_cm`, `tambah_dbh_cm_th`, `o2_kg_per_pohon_th`, `jumlah_pohon_unesa`, dan `o2_total_kg_th`. |
| `GET` | `/api/dataset` | — | JSON objek berisi `stats` (`dataset_stats.json`), `metrics` (`metrics.json`), `history` (`history.json`), `total_master`, dan daftar nama berkas sampel citra per spesies. |
| `POST` | `/api/predict` | `multipart/form-data`: `image` (file gambar) **atau** `manual` (kode `S01`–`S25`), `dbh` (opsional, cm), `riap` (opsional, cm/th) | JSON berisi daftar `top` (3 kandidat spesies teratas beserta probabilitas TTA), nilai `dbh_dipakai_cm`, estimasi `o2_kg_per_pohon_th`, dan proyeksi `o2_total_unesa_kg_th`. Otomatis menyimpan hasil utama ke tabel `predictions`. |
| `POST` | `/api/log-search` | `application/json`: `keyword` (min. 2 karakter), `jumlah_hasil` (integer) | JSON `{ "ok": true }`. Mencatat kata kunci pencarian spesies dari frontend ke tabel `search_logs`. |
| `GET` | `/api/history` | — | JSON array berisi hingga 100 riwayat prediksi terbaru dari tabel `predictions` (`ORDER BY created_at DESC`). |
| `GET` | `/api/export-search` | — | Unduhan berkas `riwayat_pencarian_unesa.csv` (`utf-8-sig`, delimiter `;`) berisi seluruh log pencarian dari tabel `search_logs`. |
| `GET` | `/api/export-predictions` | — | Unduhan berkas `riwayat_prediksi_unesa.csv` (`utf-8-sig`, delimiter `;`) berisi seluruh riwayat prediksi CNN & manual dari tabel `predictions`. |

---

## 10. Formulasi Matematis Biomassa & Oksigen

Perhitungan oksigen bersih tahunan ($\text{kg } O_2/\text{pohon/tahun}$) diimplementasikan di `scripts/00_build_tables.py` dan `app/app.py` melalui 5 tahapan persamaan:

1. **Biomassa Atas Permukaan Tanah / *Aboveground Biomass* (Chave dkk., 2014, Persamaan 7 dengan faktor tekanan lingkungan $E = 0$):**
   $$\text{AGB}(D) = \exp\left(-1{,}803 + 0{,}976 \ln(\rho) + 2{,}673 \ln(D) - 0{,}0299 (\ln D)^2\right) \quad [\text{kg}]$$
2. **Pertambahan Biomassa Atas Permukaan Tahunan ($\Delta \text{AGB}$):**
   $$\Delta \text{AGB} = \text{AGB}(D + \Delta D) - \text{AGB}(D) \quad [\text{kg/tahun}]$$
3. **Pertambahan Biomassa Total ($\Delta B$, mencakup biomassa akar dengan rasio $R = 0{,}24$; IPCC, 2003, Tabel 3A.1.8):**
   $$\Delta B = \Delta \text{AGB} \times (1 + 0{,}24) = \Delta \text{AGB} \times 1{,}24 \quad [\text{kg/tahun}]$$
4. **Serapan Karbon Bersih Tahunan ($\Delta C$, fraksi karbon biomassa kering $= 0{,}47$; IPCC, 2006, Tabel 4.3):**
   $$\Delta C = \Delta B \times 0{,}47 \quad [\text{kg C/tahun}]$$
5. **Produksi Oksigen Bersih Tahunan ($O_2$, rasio massa molekul $O_2 / C = 32/12$; Nowak dkk., 2007):**
   $$O_2 = \Delta C \times \frac{32}{12} \quad [\text{kg } O_2/\text{tahun}]$$

**Keterangan Variabel:**
- $\rho$ : Berat jenis kayu spesifik spesies/genus ($\text{g/cm}^3$)
- $D$ : Diameter batang setinggi dada / DBH ($\text{cm}$)
- $\Delta D$ : Riap pertumbuhan diameter tahunan ($\text{cm/tahun}$)

---

## 11. Sumber Data, Lisensi & Keterbatasan

### Sumber Data & Kepatuhan Lisensi
- **Data Survei Lapangan:** Inventarisasi pohon Hutan Kampus UNESA (`Pemetaan_Pohon_Hutan_Unesa.xlsx`, sheet `Pohon Hutan Unesa`).
- **Dataset Citra:** Diunduh melalui API resmi **iNaturalist** dan **GBIF** hanya pada observasi berlisensi Creative Commons terbuka. Seluruh kredit fotografer, jenis lisensi, dan tautan observasi asal dicatat di `data/processed/attribution.csv`. Berkas gambar mentah, olahan, maupun karantina tidak disertakan di repositori ini.

### Keterbatasan Sistem
1. **Variasi Sudut Pengambilan Gambar:** Dataset *crowdsourced* memuat beragam perspektif (siluet pohon utuh jarak jauh, daun majemuk, bunga, maupun kulit batang), sehingga spesies dengan morfologi daun serupa masih berpotensi tertukar (akurasi uji 77,85%).
2. **Estimasi Riap Diameter ($\Delta D$) & Kerapatan Kayu ($\rho$):** Sebagian besar spesies belum memiliki data pengukuran riap diameter multi-tahun spesifik lingkungan kampus sehingga masih menggunakan estimasi kelas pertumbuhan literatur.
3. **Oksigen Bersih vs Fotosintesis Bruto:** Nilai keluaran merepresentasikan estimasi produksi oksigen bersih dari akumulasi biomassa tahunan (*net oxygen production*), bukan laju pelepasan oksigen fotosintesis kotor sesaat.
4. **Kalibrasi Alometrik Perkotaan:** Persamaan alometrik hutan tropis alami dapat memberikan estimasi biomassa yang lebih tinggi dibandingkan pohon yang tumbuh di lanskap perkotaan/kampus terbuka.

---

## 12. Daftar Pustaka

1. Chave, J., Réjou-Méchain, M., Búrquez, A., Chidumayo, E., Colgan, M. S., Delitti, W. B., ... & Vieilledent, G. (2014). Improved allometric models to estimate the aboveground biomass of tropical trees. *Global Change Biology*, 20(10), 3177–3190.
2. IPCC. (2003). *Good Practice Guidance for Land Use, Land-Use Change and Forestry* (J. Penman, M. Gytarsky, T. Hiraishi, T. Krug, D. Kruger, R. Pipatti, L. Buendia, K. Miwa, T. Ngara, K. Tanabe, & F. Wagner, Eds.). Institute for Global Environmental Strategies (IGES), Hayama, Kanagawa, Japan. ISBN 4-88788-003-0.
3. IPCC. (2006). *2006 IPCC Guidelines for National Greenhouse Gas Inventories, Volume 4: Agriculture, Forestry and Other Land Use (Chapter 4: Forest Land)*. Institute for Global Environmental Strategies (IGES).
4. Nowak, D. J., Hoehn, R., & Crane, D. E. (2007). Oxygen production by urban trees in the United States. *Arboriculture & Urban Forestry*, 33(3), 220–226.
5. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *Proceedings of the 36th International Conference on Machine Learning (ICML)*, 6105–6114.
6. Zanne, A. E., Lopez-Gonzalez, G., Coomes, D. A., Ilic, J., Jansen, S., Lewis, S. L., ... & Chave, J. (2009). Data from: Towards a worldwide wood economics spectrum (Global Wood Density Database v1). *Dryad Digital Repository*.

---

## 👨‍💻 Penulis
**Gigih Dwirahmadi Palatangara** — Mahasiswa Program Studi S1 Teknik Elektro, Universitas Negeri Surabaya

**fajar Kurniawan** — Mahasiswa Program Studi S1 Teknik Elektro, Universitas Negeri Surabaya

**Billy Aginata Bukit** — Mahasiswa Program Studi S1 Teknik Elektro, Universitas Negeri Surabaya