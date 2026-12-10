"""Langkah 5 (opsional): model HIBRIDA = EfficientNet-B0 (ekstraksi fitur, 1280 angka/gambar) + Random Forest (klasifikasi).
Memakai gambar hasil 02_preprocess.py (split train/val/test yang SAMA dengan CNN), jadi perbandingannya adil.
  python scripts/05_hybrid_rf.py                      -> ekstrak fitur (disimpan CSV), latih RF, evaluasi, bandingkan dengan CNN
  python scripts/05_hybrid_rf.py --backbone finetuned -> fitur dari model.pt hasil 03_train.py (bukan ImageNet murni)
  python scripts/05_hybrid_rf.py --predict foto.jpg   -> tebak satu foto dengan model hibrida
Hasil: data/processed/features_<backbone>.csv, models/rf_model.joblib, models/rf_metrics.json, models/perbandingan.csv"""
import argparse, json, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/processed/images"; P = ROOT / "data/processed"; M = ROOT / "models"
ap = argparse.ArgumentParser(); ap.add_argument("--backbone", choices=["imagenet", "finetuned"], default="imagenet")
ap.add_argument("--trees", type=int, default=500); ap.add_argument("--refresh", action="store_true"); ap.add_argument("--predict")
a = ap.parse_args()

def backbone():  # torch di-import di sini saja
    import torch, torch.nn as nn
    from torchvision import models
    net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if a.backbone == "imagenet" else None)
    if a.backbone == "finetuned":
        net.classifier[1] = nn.Linear(1280, len(json.load(open(M / "class_names.json"))))
        net.load_state_dict(torch.load(M / "model.pt", map_location="cpu"))
    net.classifier = nn.Identity()  # keluaran = vektor fitur 1280 angka
    return net.eval()
def tfm():
    from torchvision import transforms as T
    return T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

if a.predict:
    import torch; from PIL import Image
    pk = joblib.load(M / "rf_model.joblib"); a.backbone = pk["backbone"]; net = backbone()
    with torch.no_grad(): f = net(tfm()(Image.open(a.predict).convert("RGB")).unsqueeze(0)).numpy()
    sp = pd.read_csv(P / "species_selected.csv").set_index("kode")["nama_lokal"].to_dict(); pr = pk["rf"].predict_proba(f)[0]
    for i in np.argsort(pr)[::-1][:3]: print(f"{sp.get(pk['rf'].classes_[i], pk['rf'].classes_[i]):20s} {pr[i]*100:5.1f}%")
    raise SystemExit

csv = P / f"features_{a.backbone}.csv"
if csv.exists() and not a.refresh: df = pd.read_csv(csv); print("fitur dibaca dari", csv.name)
else:
    import torch; from torchvision import datasets; from torch.utils.data import DataLoader
    net = backbone(); parts = []
    for s in ["train", "val", "test"]:
        ds = datasets.ImageFolder(D / s, tfm()); X = []
        with torch.no_grad():
            for i, (x, _) in enumerate(DataLoader(ds, 64, num_workers=0)): X.append(net(x).numpy()); print(s, i + 1, "batch", end="\r")
        parts.append(pd.DataFrame(np.concatenate(X), columns=[f"f{i}" for i in range(1280)]).assign(
            split=s, kode=[ds.classes[t] for t in ds.targets], file=[Path(p).name for p, _ in ds.samples]))
    df = pd.concat(parts, ignore_index=True); df.to_csv(csv, index=False, float_format="%.4f"); print("\nfitur disimpan:", csv.name, df.shape)

fc = [c for c in df.columns if c[0] == "f" and c[1:].isdigit()]; tr, va, te = (df[df.split == s] for s in ["train", "val", "test"])
rf = RandomForestClassifier(n_estimators=a.trees, class_weight="balanced", n_jobs=-1, random_state=42).fit(tr[fc], tr.kode)
classes = sorted(df.kode.unique()); pred = rf.predict(te[fc])
rep = classification_report(te.kode, pred, labels=classes, output_dict=True, zero_division=0)
json.dump({"test_acc": rep["accuracy"], "macro_f1": rep["macro avg"]["f1-score"], "val_acc": float((rf.predict(va[fc]) == va.kode).mean()),
           "report": rep, "confusion": confusion_matrix(te.kode, pred, labels=classes).tolist(), "classes": classes,
           "backbone": a.backbone, "trees": a.trees}, open(M / "rf_metrics.json", "w"), indent=1)
joblib.dump({"rf": rf, "backbone": a.backbone}, M / "rf_model.joblib", compress=3)
rows = [("Hibrida: EfficientNet-B0 (" + a.backbone + ") + Random Forest", rep["accuracy"], rep["macro avg"]["f1-score"])]
if (M / "metrics.json").exists():
    c = json.load(open(M / "metrics.json")); rows.insert(0, ("CNN EfficientNet-B0 (fine-tuning)", c["test_acc"], c["macro_f1"]))
out = pd.DataFrame(rows, columns=["model", "akurasi_uji", "f1_makro"]).round(4); out.to_csv(M / "perbandingan.csv", index=False)
print("\n", out.to_string(index=False))
