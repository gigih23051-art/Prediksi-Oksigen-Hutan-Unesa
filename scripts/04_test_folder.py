"""Langkah 4 (opsional): uji model pada foto BARU yang tidak pernah dipakai training (mis. foto lapangan UNESA).
Susun foto seperti ini:  data/uji_lapangan/S01/foto1.jpg, data/uji_lapangan/S02/foto2.jpg ... (nama folder = kode spesies)
Jalankan: python scripts/04_test_folder.py            (atau: --dir lokasi_lain)
Hasil: ringkasan di terminal + models/hasil_uji_lapangan.csv"""
import argparse, json, torch, torch.nn as nn, pandas as pd
from pathlib import Path
from PIL import Image
from torchvision import models, transforms as T
ROOT = Path(__file__).resolve().parents[1]; M = ROOT / "models"
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(ROOT / "data/uji_lapangan")); a = ap.parse_args()
names = json.load(open(M / "class_names.json")); net = models.efficientnet_b0()
net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(names))
net.load_state_dict(torch.load(M / "model.pt", map_location="cpu")); net.eval()
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
sp = pd.read_csv(ROOT / "data/processed/species_selected.csv").set_index("kode")["nama_lokal"].to_dict()
rows = []
for d in sorted(p for p in Path(a.dir).iterdir() if p.is_dir()):
    for f in sorted(d.iterdir()):
        try: im = Image.open(f).convert("RGB")
        except Exception: continue
        with torch.no_grad(): pr = torch.softmax(net(tf(im).unsqueeze(0)), 1)[0]
        p, i = pr.max(0)
        rows.append(dict(file=f"{d.name}/{f.name}", asli=d.name, prediksi=names[i], nama_asli=sp.get(d.name, ""),
                         nama_prediksi=sp.get(names[i], ""), keyakinan=round(p.item(), 3), benar=d.name == names[i]))
if not rows: raise SystemExit(f"Tidak ada foto di {a.dir}/<kode>/")
df = pd.DataFrame(rows); df.to_csv(M / "hasil_uji_lapangan.csv", index=False)
print(f"Akurasi: {df.benar.mean():.3f} ({df.benar.sum()}/{len(df)} foto benar)")
print(df.groupby("nama_asli").benar.agg(["mean", "count"]).rename(columns={"mean": "akurasi", "count": "jumlah"}).round(2).to_string())
print("Salah tebak:"); print(df[~df.benar][["file", "nama_asli", "nama_prediksi", "keyakinan"]].to_string(index=False))
