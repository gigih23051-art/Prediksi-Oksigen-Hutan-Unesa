"""Langkah 3: transfer learning EfficientNet-B0 (PyTorch). Fase 1 latih head, fase 2 fine-tune semua layer.
Jalankan: python scripts/03_train.py --epochs1 5 --epochs2 12   -> models/model.pt, class_names.json, history.json, metrics.json"""
import argparse, json, torch, torch.nn as nn, numpy as np
from pathlib import Path
from torchvision import datasets, transforms as T, models
from sklearn.metrics import classification_report, confusion_matrix
ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data/processed/images"; M = ROOT / "models"; M.mkdir(exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--epochs1", type=int, default=5); ap.add_argument("--epochs2", type=int, default=12)
ap.add_argument("--bs", type=int, default=32); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(42)
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
aug = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1)), T.RandomHorizontalFlip(), T.ColorJitter(0.3, 0.3, 0.3, 0.05), T.RandomRotation(15), T.ToTensor(), norm])
plain = T.Compose([T.ToTensor(), norm])
ds = {s: datasets.ImageFolder(D / s, aug if s == "train" else plain) for s in ["train", "val", "test"]}
dl = {s: torch.utils.data.DataLoader(ds[s], a.bs, shuffle=(s == "train"), num_workers=0) for s in ds}
names = ds["train"].classes; json.dump(names, open(M / "class_names.json", "w"))
net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(names)); net.to(dev)
cw = torch.tensor(1.0 / np.bincount(ds["train"].targets), dtype=torch.float); cw = (cw / cw.mean()).to(dev)  # imbalance
lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.1); hist = []
def run(split, opt=None):
    net.train(opt is not None); tl = tc = n = 0
    with torch.set_grad_enabled(opt is not None):
        for x, y in dl[split]:
            x, y = x.to(dev), y.to(dev); o = net(x); l = lossf(o, y)
            if opt: opt.zero_grad(); l.backward(); opt.step()
            tl += l.item() * len(y); tc += (o.argmax(1) == y).sum().item(); n += len(y)
    return tl / n, tc / n
best = 0
for phase, ep, lr in [(1, a.epochs1, 1e-3), (2, a.epochs2, 1e-4)]:
    for p in net.features.parameters(): p.requires_grad = (phase == 2)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    for e in range(ep):
        trl, tra = run("train", opt); vl, va = run("val")
        hist.append(dict(fase=phase, epoch=len(hist) + 1, train_loss=trl, train_acc=tra, val_loss=vl, val_acc=va))
        print(f"fase{phase} ep{e+1} train_acc={tra:.3f} val_acc={va:.3f}")
        if va >= best: best = va; torch.save(net.state_dict(), M / "model.pt")
net.load_state_dict(torch.load(M / "model.pt", map_location=dev)); net.eval(); ys, ps = [], []
with torch.no_grad():
    for x, y in dl["test"]: ps += net(x.to(dev)).argmax(1).cpu().tolist(); ys += y.tolist()
rep = classification_report(ys, ps, target_names=names, output_dict=True, zero_division=0)
json.dump(hist, open(M / "history.json", "w"), indent=1)
json.dump({"test_acc": rep["accuracy"], "macro_f1": rep["macro avg"]["f1-score"], "report": rep,
           "confusion": confusion_matrix(ys, ps).tolist(), "classes": names}, open(M / "metrics.json", "w"), indent=1)
print("TEST acc", round(rep["accuracy"], 4), "macro-F1", round(rep["macro avg"]["f1-score"], 4))
