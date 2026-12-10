# Sistem Prediksi Produksi Oksigen Tahunan Pohon Hutan UNESA

Proyek mata kuliah **Artificial Intelligence & Big Data** (S1 Teknik Elektro, Universitas Negeri Surabaya).
Sistem mengenali **spesies pohon dari foto** memakai deep learning (CNN EfficientNet-B0), lalu menghitung
**oksigen bersih per pohon per tahun** dengan rumus alometrik dan mengalikannya dengan jumlah pohon di Hutan UNESA.

> Tambahkan tangkapan layar dashboard di `docs/dashboard.png` lalu tampilkan di sini:
> `![Dashboard](docs/dashboard.png)`

## Fitur
- Prediksi spesies dari satu atau beberapa foto satu pohon (hasil dirata-ratakan), menampilkan 3 tebakan teratas.
- Kalkulator oksigen: satu pohon, beberapa pohon, atau seluruh Hutan UNESA, dengan rumus ditampilkan langkah demi langkah.
- Dashboard dataset (statistik, sebaran per spesies, contoh gambar) dan model (akurasi, F1 per spesies, confusion matrix).
- Pipeline data lengkap: unduh foto, preprocessing, pelatihan, evaluasi, dan uji foto lapangan.

## Hasil
| Model | Data | Akurasi uji | F1 makro |
|---|---|---|---|
| CNN EfficientNet-B0 (fine-tuning) | 250 foto/kelas | 64,9% | 65,1% |
| CNN EfficientNet-B0 (fine-tuning) | 500 foto/kelas (11.564 gambar bersih) | 71,5% | 71,2% |
| Hibrida CNN + Random Forest | 250 foto/kelas | 48,9% | 48,1% |

Pembagian data per spesies: 70% latih (8.094), 15% validasi (1.735), 15% uji (1.735). Foto berasal dari iNaturalist,
bukan dari kampus, sehingga akurasi pada foto lapangan UNESA dapat berbeda.

## Struktur proyek
```
app/                 website Flask (app.py) dan templates (index.html, kalkulator.html)
scripts/
  00_build_tables.py     Excel survei -> tabel spesies dan parameter oksigen
  01_download_images.py  unduh foto dari iNaturalist (research grade, lisensi terbuka)
  02a_classify_parts.py  (opsional) pilah foto per bagian tumbuhan dengan CLIP
  02_preprocess.py       bersihkan, resize 224x224, bagi 70/15/15
  03_train.py            latih EfficientNet-B0 (hyperparameter lewat argumen)
  04_test_folder.py      uji dengan foto lapangan
  05_hybrid_rf.py        (opsional) pembanding CNN + Random Forest
data/                data mentah, hasil olahan, dan atribusi foto
models/              model terlatih dan metrik
```

## Instalasi
Butuh Python 3.10 atau lebih baru.
```
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>
python -m venv venv
venv\Scripts\activate          # Windows (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

## Cara menjalankan
```
python scripts/00_build_tables.py
python scripts/01_download_images.py --per-class 500
python scripts/02_preprocess.py
python scripts/03_train.py
python app/app.py
```
Buka `http://127.0.0.1:5000`. Kalkulator oksigen ada di `/kalkulator`.
Pelatihan di CPU lambat, jadi disarankan memakai GPU (misalnya Google Colab).
Contoh mengatur hyperparameter dan mencatat percobaan: `python scripts/03_train.py --lr2 1e-4 --name percobaan1`
(hasil tersimpan di `models/runs/percobaan1/` dan `models/eksperimen.csv`).

## Data dan lisensi foto
- Daftar pohon: survei pemetaan Hutan UNESA.
- Foto: [iNaturalist](https://www.inaturalist.org) lewat API resmi, hanya pengamatan *research grade* berlisensi Creative Commons.
  Pemilik dan lisensi tiap foto dicatat di `data/processed/attribution.csv`. **Foto tidak disertakan di repositori ini**;
  jalankan `01_download_images.py` untuk mengunduhnya sendiri dan patuhi lisensi tiap foto (sebagian berlisensi NC).

## Perhitungan oksigen
Oksigen bersih dari pertumbuhan biomassa tahunan:
1. `AGB = exp(-1,803 + 0,976 ln ρ + 2,673 ln D - 0,0299 (ln D)²)` (Chave dkk., 2014)
2. `ΔAGB = AGB(D + ΔD) - AGB(D)`
3. `ΔB = ΔAGB × 1,24` (rasio akar 0,24, IPCC GPG LULUCF)
4. `ΔC = ΔB × 0,47` (IPCC 2006)
5. `O₂ = ΔC × 32/12` (Nowak dkk., 2007)

ρ = berat jenis kayu (Global Wood Density Database), D = DBH (cm), ΔD = riap diameter per tahun.
Sumber lengkap per parameter ada di `scripts/00_build_tables.py`, `data/processed/species_selected.csv`, dan halaman kalkulator.

## Keterbatasan
- Akurasi top-1 sekitar 71%; foto dalam satu kelas beragam (pohon, daun, bunga) dan ada overfitting (akurasi latih jauh di atas validasi).
- Riap diameter dan DBH tipikal sebagian besar spesies masih estimasi, belum bersumber khusus spesies.
- Hasil oksigen adalah estimasi **bersih** dari pertumbuhan biomassa, bukan produksi bruto fotosintesis.
- Persamaan alometrik standar dapat melebihkan biomassa pohon kota.

## Rujukan utama
- Nowak, D.J., Hoehn, R., & Crane, D.E. (2007). Oxygen production by urban trees in the United States. *Arboriculture & Urban Forestry*, 33(3), 220-226.
- Chave, J., dkk. (2014). Improved allometric models to estimate the aboveground biomass of tropical trees. *Global Change Biology*, 20(10), 3177-3190.
- IPCC (2006). *2006 IPCC Guidelines for National Greenhouse Gas Inventories*, Vol. 4.
- Tan, M., & Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.

## Penulis
Gigih, S1 Teknik Elektro, Universitas Negeri Surabaya.

## Lisensi
Tentukan lisensi kode (misalnya MIT) dan tambahkan berkas `LICENSE`.
