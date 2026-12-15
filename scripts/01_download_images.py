"""Langkah 1: unduh foto dari iNaturalist + fallback otomatis ke GBIF API (khususnya untuk S07 Tabebuya Putih).
Jalankan: python scripts/01_download_images.py --per-class 500
Hasil: data/images_raw/<kode>/*.jpg + data/processed/attribution.csv (WAJIB disitasi di laporan)."""
import argparse, hashlib, time, requests, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INAT_API = "https://api.inaturalist.org/v1"
GBIF_API = "https://api.gbif.org/v1"
LIC = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"

# Sinonim nama ilmiah tambahan untuk pencarian GBIF pada spesies yang datanya sedikit
SYNONYMS = {
    "S07": ["Tabebuia roseoalba", "Handroanthus roseoalbus"]
}

# DatasetKey iNaturalist di GBIF (dikecualikan agar tidak mengunduh foto yang sama dua kali)
INAT_GBIF_DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"

ap = argparse.ArgumentParser()
ap.add_argument("--per-class", type=int, default=500)
a = ap.parse_args()

sess = requests.Session()
sess.headers.update({
    "User-Agent": "PrediksiOksigenHutanUnesa/1.0 (Academic Research Project; Python requests)"
})

def get_json(url, params=None, retries=5):
    for attempt in range(retries):
        try:
            res = sess.get(url, params=params, timeout=30)
            if res.status_code == 200 and res.text.strip():
                return res.json()
            if res.status_code in (429, 500, 502, 503, 504):
                wait = 5 * (attempt + 1)
                print(f"  [Server sibuk HTTP {res.status_code}, tunggu {wait}s...]")
                time.sleep(wait)
                continue
            print(f"  [HTTP {res.status_code}] Gagal membaca JSON dari {url}")
            return None
        except Exception as e:
            wait = 3 * (attempt + 1)
            print(f"  [Koneksi error: {e}, coba lagi dalam {wait}s...]")
            time.sleep(wait)
    return None

def download_from_gbif(kode, scientific_names, out_dir, current_got, target_count, rows_list):
    """Menarik foto tambahan berlisensi terbuka dari GBIF API (di luar dataset iNaturalist)."""
    got = current_got
    for sci_name in scientific_names:
        if got >= target_count:
            break
        match = get_json(f"{GBIF_API}/species/match", params={"name": sci_name, "strict": "false"})
        if not match or not match.get("usageKey"):
            continue
        taxon_key = match["usageKey"]
        print(f"  [GBIF] Mencari '{sci_name}' (usageKey={taxon_key})...")

        offset = 0
        limit = 100
        while got < target_count and offset < 1500:
            occ = get_json(f"{GBIF_API}/occurrence/search", params={
                "taxonKey": taxon_key,
                "mediaType": "StillImage",
                "limit": limit,
                "offset": offset
            })
            if not occ or not occ.get("results"):
                break

            for rec in occ["results"]:
                if got >= target_count:
                    break
                # Lewati record yang berasal dari iNaturalist agar tidak duplikat
                if rec.get("datasetKey") == INAT_GBIF_DATASET:
                    continue

                media_list = rec.get("media") or []
                for m in media_list[:1]:  # 1 foto per observasi/spesimen
                    if got >= target_count:
                        break
                    img_url = m.get("identifier")
                    if not img_url or not img_url.startswith("http"):
                        continue

                    url_hash = hashlib.md5(img_url.encode("utf-8")).hexdigest()[:12]
                    dest = out_dir / f"gbif_{url_hash}.jpg"
                    if dest.exists():
                        continue

                    try:
                        img = sess.get(img_url, timeout=25)
                        ctype = img.headers.get("Content-Type", "")
                        if img.status_code == 200 and len(img.content) > 5000 and "image" in ctype:
                            dest.write_bytes(img.content)
                            got += 1
                            lic = m.get("license") or rec.get("license") or "GBIF-Open"
                            creator = m.get("creator") or rec.get("recordedBy") or "GBIF Contributor"
                            src_url = rec.get("references") or f"https://www.gbif.org/occurrence/{rec.get('key')}"
                            rows_list.append([kode, dest.name, lic, creator, src_url])
                    except Exception:
                        pass
                    time.sleep(0.25)

            offset += limit
            time.sleep(0.5)
    return got

sp = pd.read_csv(ROOT / "data/processed/species_selected.csv")
attr = ROOT / "data/processed/attribution.csv"
rows = []

for _, r in sp.iterrows():
    out = ROOT / "data/images_raw" / r.kode
    out.mkdir(parents=True, exist_ok=True)
    got = len(list(out.glob("*.jpg")))

    if got >= a.per_class:
        print(f"{r.kode} {r.nama_ilmiah}: sudah lengkap ({got}/{a.per_class} foto), dilewati.")
        continue

    # 1. Tahap pertama: tarik dari iNaturalist API
    t = get_json(f"{INAT_API}/taxa/autocomplete", params={"q": r.nama_ilmiah, "per_page": 1})
    if t and t.get("results"):
        tid = t["results"][0]["id"]
        page = 1
        q_grade = "research,needs_id" if r.kode == "S07" else "research"
        print(f"{r.kode} {r.nama_ilmiah} (iNat taxon {tid}): sudah ada {got}, mengunduh hingga {a.per_class}...")

        while got < a.per_class and page <= 20:
            o = get_json(f"{INAT_API}/observations", params={
                "taxon_id": tid,
                "quality_grade": q_grade,
                "photos": "true",
                "photo_license": LIC,
                "per_page": 100,
                "page": page,
                "order_by": "votes"
            })
            if not o or not o.get("results"):
                break

            for ob in o["results"]:
                for ph in ob["photos"][:1]:
                    if got >= a.per_class:
                        break
                    dest = out / f"inat_{ph['id']}.jpg"
                    if dest.exists():
                        continue
                    try:
                        img = sess.get(ph["url"].replace("square", "medium"), timeout=30)
                        if img.status_code == 200 and len(img.content) > 1000:
                            dest.write_bytes(img.content)
                            got += 1
                            rows.append([r.kode, dest.name, ph.get("license_code"), ph.get("attribution"), ob.get("uri")])
                    except Exception as e:
                        print("  gagal unduh gambar iNat:", e)
                    time.sleep(0.4)
            page += 1
            time.sleep(1.0)

    # 2. Tahap kedua (Fallback): jika masih kurang dari target (mis. S07 Tabebuya Putih), lanjut ke GBIF API
    if got < a.per_class:
        sci_list = SYNONYMS.get(r.kode, [r.nama_ilmiah])
        got = download_from_gbif(r.kode, sci_list, out, got, a.per_class, rows)

    print(f"  -> Total {r.kode} ({r.nama_lokal}): {got} foto")

if rows:
    new = pd.DataFrame(rows, columns=["kode", "file", "lisensi", "atribusi", "sumber_url"])
    if attr.exists():
        new = pd.concat([pd.read_csv(attr), new]).drop_duplicates(["kode", "file"])
    new.to_csv(attr, index=False)

print("Selesai mengunduh semua foto.")