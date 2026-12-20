"""Langkah 2: preprocessing. Validasi -> filter kualitas -> hapus duplikat (aHash) -> resize 260 -> split stratified 70/15/15.
Hasil: data/processed/images/<split>/<kode>/*.jpg, manifest.csv (metadata seluruh gambar), dataset_stats.json."""
import json, shutil, hashlib, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/images_raw"
OUT = ROOT / "data/processed/images"
SIZE, MIN_SIDE, BLUR_T = 260, 200, 35.0


def ahash(im):  # perceptual hash 8x8
    g = np.asarray(im.convert("L").resize((8, 8)), dtype=float)
    return "".join("1" if v else "0" for v in (g > g.mean()).flatten())


def sharp(im):  # varians gradien sederhana sbg ukuran blur
    g = np.asarray(im.convert("L").resize((256, 256)), dtype=float)
    return float(np.var(np.diff(g, axis=0)) + np.var(np.diff(g, axis=1)))


rows, seen, rej = [], set(), {"rusak": 0, "kecil": 0, "blur": 0, "duplikat": 0}
for cdir in sorted(RAW.glob("S*")):
    for f in sorted(cdir.iterdir()):
        try:
            im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        except Exception:
            rej["rusak"] += 1
            continue
        if min(im.size) < MIN_SIDE:
            rej["kecil"] += 1
            continue
        s = sharp(im)
        if s < BLUR_T:
            rej["blur"] += 1
            continue
        h = ahash(im)
        if h in seen:
            rej["duplikat"] += 1
            continue
        seen.add(h)
        rows.append(dict(
            kode=cdir.name,
            file=f.name,
            w=im.size[0],
            h=im.size[1],
            sharpness=round(s, 1),
            hash=h,
            asal="inat" if f.name.startswith("inat_") else "lapangan",
        ))

df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("Tidak ada gambar di data/images_raw/<kode>/. Jalankan 01_download_images.py dulu.")

cnt = df.kode.value_counts()
keep = cnt[cnt >= 10].index
print("kelas dibuang (<10 gambar):", list(cnt[cnt < 10].index))
df = df[df.kode.isin(keep)].reset_index(drop=True)

tr, rest = train_test_split(df, test_size=0.30, stratify=df.kode, random_state=42)
va, te = train_test_split(rest, test_size=0.50, stratify=rest.kode, random_state=42)
df["split"] = "train"
df.loc[va.index, "split"] = "val"
df.loc[te.index, "split"] = "test"

if OUT.exists():
    shutil.rmtree(OUT)

for _, r in df.iterrows():
    d = OUT / r.split / r.kode
    d.mkdir(parents=True, exist_ok=True)
    im = ImageOps.fit(ImageOps.exif_transpose(Image.open(RAW / r.kode / r.file)).convert("RGB"), (SIZE, SIZE))
    im.save(d / (Path(r.file).stem + ".jpg"), quality=92)

df.drop(columns="hash").to_csv(ROOT / "data/processed/manifest.csv", index=False)
st = {
    "total": len(df),
    "ditolak": rej,
    "per_split": df.split.value_counts().to_dict(),
    "per_kelas": df.kode.value_counts().sort_index().to_dict(),
    "per_asal": df.asal.value_counts().to_dict(),
}
json.dump(st, open(ROOT / "data/processed/dataset_stats.json", "w"), indent=1)
print(json.dumps(st, indent=1))