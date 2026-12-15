# 🌳 Sistem Prediksi Produksi Oksigen Tahunan Pohon Hutan UNESA

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B2-ee4c2c?logo=pytorch)
![Flask](https://img.shields.io/badge/Web_App-Flask-000000?logo=flask)
![Accuracy](https://img.shields.io/badge/Test_Accuracy-77.17%25-brightgreen)
![Macro F1](https://img.shields.io/badge/Macro_F1-77.06%25-brightgreen)

Sistem berbasis *Computer Vision* dan pemodelan alometrik ekologis untuk **mengenali 25 spesies pohon dari citra foto** menggunakan arsitektur **CNN EfficientNet-B2 + Test-Time Augmentation (TTA)**, kemudian mengestimasi **serapan karbon dan produksi oksigen bersih ($O_2$) tahunan** baik pada tingkat individu pohon maupun keseluruhan populasi **971 pohon** di Hutan Kampus Universitas Negeri Surabaya (UNESA).

Proyek ini dikembangkan untuk mata kuliah **Artificial Intelligence & Big Data** — Program Studi S1 Teknik Elektro, Universitas Negeri Surabaya.

---

## 📋 Daftar Isi
1. [Latar Belakang & Arsitektur Sistem](#1-latar-belakang--arsitektur-sistem)
2. [Fitur Utama Aplikasi](#2-fitur-utama-aplikasi)
3. [Daftar 25 Spesies & Parameter Alometrik](#3-daftar-25-spesies--parameter-alometrik)
4. [Pipeline Data & Metodologi Pelatihan](#4-pipeline-data--metodologi-pelatihan)
5. [Hasil Evaluasi & Perkembangan Model](#5-hasil-evaluasi--perkembangan-model)
6. [Struktur Direktori Proyek](#6-struktur-direktori-proyek)
7. [Instalasi & Panduan Menjalankan](#7-instalasi--panduan-menjalankan)
8. [Dokumentasi Endpoint API](#8-dokumentasi-endpoint-api)
9. [Rumus Perhitungan Biomassa & Oksigen](#9-rumus-perhitungan-biomassa--oksigen)
10. [Sumber Data, Lisensi & Keterbatasan](#10-sumber-data-lisensi--keterbatasan)

---

## 1. Latar Belakang & Arsitektur Sistem

Inventarisasi vegetasi dan perhitungan jasa ekosistem hutan kampus umumnya membutuhkan identifikasi taksonomi manual oleh ahli botani sebelum dapat dihitung kapasitas serapan karbon maupun produksi oksigennya. Sistem ini mengotomatiskan alur tersebut melalui empat tahap terintegrasi:

```text
[Foto Pohon (Lapangan/Unggahan)]
       │
       ▼
[Prapemrosesan Citra: EXIF Auto-Rotate + Padding/Resize 260×260 + Normalisasi ImageNet]
       │
       ▼
[Klasifikasi CNN EfficientNet-B2 + Test-Time Augmentation (Original + Horizontal Flip)]
       │  ├──► Top-3 Kandidat Spesies & Skor Probabilitas
       ▼
[Lookup Parameter Spesies (GWDD ρ, DBH Tipikal/Input, Riap ΔD, Populasi UNESA)]
       │
       ▼
[Model Alometrik Chave dkk. (2014) + IPCC (2006) + Nowak dkk. (2007)]
       │
       └──► Estimasi AGB (kg), ΔAGB (kg/th), Serapan Karbon (kg C/th), & Produksi O₂ (kg/th)