"""Langkah 0: bersihkan Excel -> species_master.csv, lalu hitung oksigen per pohon -> species_selected.csv
Metode: Chave et al. (2014) eq.7 AGB=exp(-1.803-0.976E+0.976ln(rho)+2.673lnD-0.0299(lnD)^2)
Biomassa total = AGB*(1+0.24 akar); C=47%; O2 = C * 32/12. Dihitung dari PERTUMBUHAN BERSIH tahunan (net O2).
Sumber parameter: rho = Global Wood Density Database v1 (via paket BIOMASS, wsg_estimates); akar R=0,24 (IPCC GPG LULUCF T3A.1.8, hutan lembab primer tropis);
fraksi karbon 0,47 (IPCC 2006 T4.3, belum diubah di Refinement 2019); O2=C*32/12 (Nowak dkk. 2007). Riap DBH: literatur bila ada, selain itu ESTIMASI (lihat kolom riap_sumber)."""
import re, math, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
XL = ROOT / "data/raw/Pemetaan_Pohon_Hutan_Unesa.xlsx"

# --- 1. master: seluruh spesies sheet 'Pohon Hutan Unesa' ---
df = pd.read_excel(XL, sheet_name="Pohon Hutan Unesa", header=None)
hdr = df.index[df[1].astype(str).str.strip() == "ID Pohon"][0]
m = df.iloc[hdr + 1:, 1:5].copy(); m.columns = ["id", "nama_lokal", "nama_ilmiah", "jumlah"]
m = m[m["id"].astype(str).str.startswith("HU-")]
m["jumlah"] = pd.to_numeric(m["jumlah"], errors="coerce")
# baris 'Sagon' dst. bergeser kolom (nama ilmiah kosong): rapikan
m["nama_lokal"] = m["nama_lokal"].astype(str).str.strip()
m["nama_ilmiah"] = m["nama_ilmiah"].where(pd.to_numeric(m["nama_ilmiah"], errors="coerce").isna(), None)
m["nama_ilmiah"] = m["nama_ilmiah"].astype("object").where(m["nama_ilmiah"].notna(), None)
m.to_csv(ROOT / "data/processed/species_master.csv", index=False)

# --- 2. spesies terpilih (disinkronkan dengan sheet 'Pohon Hutan Unesa') ---
# (kode, lokal, ilmiah, rho g/cm3, sumber rho, DBH tipikal cm, sumber DBH, riap DBH cm/th, sumber riap, ID-di-Excel)
G, H = "GWDD v1 (tingkat spesies)", "GWDD v1 (tingkat genus)"
UG = "Literatur: UGM, hutan rakyat Karangasem"; LM = "Literatur: ULM, rehabilitasi lahan (rentang 0,48-2,29, diambil tengah)"; ES = "Estimasi kelas pertumbuhan (belum ada data spesies)"
SELECTED = [
 ("S01","Trembesi","Samanea saman",0.529,G,44.6,"survei UNESA",2.0,ES,["HU-01-02"]),
 ("S02","Angsana","Pterocarpus indicus",0.551,G,30,"asumsi",1.39,LM,["HU-01-08"]),
 ("S03","Mahoni","Swietenia mahagoni",0.582,G,30,"asumsi",1.05,UG,["HU-02-13"]),
 ("S04","Mangga","Mangifera indica",0.532,G,25,"asumsi",0.8,ES,["HU-02-10"]),
 ("S05","Flamboyan","Delonix regia",0.427,G,35,"asumsi",1.5,ES,["HU-01-01","HU-03-24"]),
 ("S06","Tabebuya Kuning","Handroanthus chrysotrichus",0.798,G,18.5,"survei UNESA",1.0,ES,["HU-02-03"]),
 ("S07","Tabebuya Putih","Tabebuia heterophylla",0.640,G,18,"asumsi",1.0,ES,["HU-02-04"]),
 ("S08","Akasia Daun Lebar","Acacia auriculiformis",0.626,G,40,"asumsi",1.43,"Literatur: UGM, Acacia sp. (jenis tidak dipastikan)",["HU-01-22"]),
 ("S09","Waru","Hibiscus tiliaceus",0.412,H,20,"asumsi",1.5,ES,["HU-02-17"]),
 ("S10","Bintaro","Cerbera manghas",0.357,G,11.8,"survei UNESA",1.0,ES,["HU-02-01"]),
 ("S11","Sawo Hijau","Chrysophyllum cainito",0.743,G,20,"asumsi",0.8,ES,["HU-01-14"]),
 ("S12","Kecrutan","Spathodea campanulata",0.345,G,25,"asumsi",2.0,ES,["HU-01-19"]),
 ("S13","Kelengkeng","Dimocarpus longan",0.781,G,15,"asumsi",0.6,ES,["HU-01-25"]),
 ("S14","Sengon","Falcataria moluccana",0.419,H+", cek ulang",25,"asumsi",1.67,UG,["HU-03-10"]),
 ("S15","Juwet","Syzygium cumini",0.631,G,26.8,"survei UNESA",1.0,ES,["HU-04-01","HU-04-03"]),
 ("S16","Kepuh","Sterculia foetida",0.488,G,25,"asumsi",1.5,ES,["HU-03-05","HU-04-07"]),
 ("S17","Putut","Bruguiera gymnorhiza",0.746,G,12,"asumsi",0.5,ES,["HU-03-01"]),
 ("S18","Jati","Tectona grandis",0.568,G,25,"asumsi",1.04,UG,["HU-01-06"]),
 ("S19","Beringin","Ficus benjamina",0.487,G,40,"asumsi",1.2,ES,["HU-02-07"]),
 ("S20","Kapuk Randu","Ceiba pentandra",0.309,G,40,"asumsi",2.5,ES,["HU-04-04"]),
 ("S21","Glodokan Tiang","Polyalthia longifolia",0.545,H,15,"asumsi",0.8,ES,["HU-02-02","HU-03-25"]),
 ("S22","Pulai","Alstonia scholaris",0.382,G,30,"asumsi",1.5,ES,["HU-02-08"]),
 ("S23","Tanjung","Mimusops elengi",0.794,G,20,"asumsi",0.6,ES,["HU-02-12"]),
 ("S24","Kenanga","Cananga odorata",0.374,G,25,"asumsi",1.2,ES,["HU-04-06"]),
 ("S25","Bisbul","Diospyros blancoi",0.686,H,15,"asumsi",0.6,ES,["HU-03-15","HU-04-09"]),
]
ROOT_SHOOT, CARBON_FRAC = 0.24, 0.47
def agb(d, rho, E=0.0):  # kg, Chave dkk. 2014 eq.7
    ld = math.log(d)
    return math.exp(-1.803 - 0.976*E + 0.976*math.log(rho) + 2.673*ld - 0.0299*ld**2)
def o2_net(d, rho, dd, root=ROOT_SHOOT, cf=CARBON_FRAC):  # kg O2 / pohon / tahun (bersih)
    return (agb(d + dd, rho) - agb(d, rho)) * (1 + root) * cf * 32 / 12
cnt = m.set_index("id")["jumlah"]
rows = []
for k, lokal, ilm, rho, rs, d, src, dd, rsrc, ids in SELECTED:
    o2 = o2_net(d, rho, dd); n = int(sum(cnt.get(i, 0) or 0 for i in ids))
    rows.append(dict(kode=k, nama_lokal=lokal, nama_ilmiah=ilm, rho_g_cm3=rho, rho_sumber=rs, dbh_tipikal_cm=d, dbh_sumber=src,
                     tambah_dbh_cm_th=dd, riap_sumber=rsrc, agb_kg=round(agb(d, rho), 1), o2_kg_per_pohon_th=round(o2, 1),
                     jumlah_pohon_unesa=n, o2_total_kg_th=round(o2 * n, 1), id_excel=";".join(ids)))
out = pd.DataFrame(rows); out.to_csv(ROOT / "data/processed/species_selected.csv", index=False)
print(out[["kode", "nama_lokal", "rho_g_cm3", "o2_kg_per_pohon_th", "jumlah_pohon_unesa", "o2_total_kg_th"]].to_string(index=False))
print("TOTAL POHON 25 spesies terpilih:", int(out.jumlah_pohon_unesa.sum()))
print("TOTAL O2 spesies terpilih (kg/th):", round(out.o2_total_kg_th.sum(), 1))