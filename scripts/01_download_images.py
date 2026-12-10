"""Langkah 1: unduh foto dari iNaturalist (research grade, lisensi terbuka) per spesies terpilih.
Jalankan: python scripts/01_download_images.py --per-class 200
Hasil: data/images_raw/<kode>/*.jpg + data/processed/attribution.csv (WAJIB disitasi di laporan).
Tambahkan foto lapangan sendiri ke data/images_raw/<kode>/ (nama file bebas) -- ini paling bernilai."""
import argparse, time, csv, requests, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; API = "https://api.inaturalist.org/v1"
LIC = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"
ap = argparse.ArgumentParser(); ap.add_argument("--per-class", type=int, default=200); a = ap.parse_args()
sp = pd.read_csv(ROOT / "data/processed/species_selected.csv")
attr = ROOT / "data/processed/attribution.csv"
rows = []
for _, r in sp.iterrows():
    out = ROOT / "data/images_raw" / r.kode; out.mkdir(parents=True, exist_ok=True)
    t = requests.get(f"{API}/taxa", params={"q": r.nama_ilmiah, "rank": "species", "per_page": 1}, timeout=30).json()
    if not t.get("results"): print("TAKSON TIDAK DITEMUKAN:", r.nama_ilmiah); continue
    tid = t["results"][0]["id"]; got = len(list(out.glob("*.jpg"))); page = 1
    print(r.kode, r.nama_ilmiah, "taxon", tid, "sudah ada", got)
    while got < a.per_class and page <= 10:
        o = requests.get(f"{API}/observations", params={"taxon_id": tid, "quality_grade": "research", "photos": "true",
            "photo_license": LIC, "per_page": 100, "page": page, "order_by": "votes"}, timeout=60).json()
        if not o.get("results"): break
        for ob in o["results"]:
            for ph in ob["photos"][:2]:
                if got >= a.per_class: break
                dest = out / f"inat_{ph['id']}.jpg"
                if dest.exists(): continue
                try:
                    img = requests.get(ph["url"].replace("square", "medium"), timeout=30)
                    if img.status_code == 200: dest.write_bytes(img.content); got += 1
                    rows.append([r.kode, dest.name, ph.get("license_code"), ph.get("attribution"), ob.get("uri")])
                except Exception as e: print("gagal", e)
                time.sleep(0.3)  # sopan terhadap server
        page += 1
    print("  ->", got, "foto")
new = pd.DataFrame(rows, columns=["kode", "file", "lisensi", "atribusi", "sumber_url"])
if attr.exists(): new = pd.concat([pd.read_csv(attr), new]).drop_duplicates(["kode", "file"])
new.to_csv(attr, index=False)
