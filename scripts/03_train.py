"""Langkah 3 (CPU-Friendly High-Accuracy): EfficientNet-B2 (260x260) + Partial Fine-Tuning + TTA (hanya di evaluasi akhir test).
Jalankan: python scripts/03_train.py --epochs1 5 --epochs2 20 --bs 16"""
import argparse, gc, json, torch, torch.nn as nn, numpy as np
from pathlib import Path
from torchvision import datasets, transforms as T, models
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/processed/images"
M = ROOT / "models"
M.mkdir(exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--epochs1", type=int, default=5)
ap.add_argument("--epochs2", type=int, default=20)
ap.add_argument("--bs", type=int, default=8)  # Bisa dinaikkan ke 16 jika RAM CPU aman
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
IMG_SIZE = 260

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
aug = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.55, 1.0)),
    T.RandomHorizontalFlip(p=0.5),
    T.TrivialAugmentWide(),
    T.ToTensor(),
    norm,
    T.RandomErasing(p=0.25)
])
plain = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), norm])

ds = {s: datasets.ImageFolder(D / s, aug if s == "train" else plain) for s in ["train", "val", "test"]}

# WeightedRandomSampler agar distribusi kelas seimbang
train_targets = np.array(ds["train"].targets)
class_weights = 1.0 / np.bincount(train_targets)
sample_weights = class_weights[train_targets]
sampler = WeightedRandomSampler(
    weights=torch.from_numpy(sample_weights).double(),
    num_samples=len(sample_weights),
    replacement=True
)

dl = {
    "train": DataLoader(ds["train"], batch_size=a.bs, sampler=sampler, num_workers=0),
    "val": DataLoader(ds["val"], batch_size=a.bs, shuffle=False, num_workers=0),
    "test": DataLoader(ds["test"], batch_size=a.bs, shuffle=False, num_workers=0)
}

names = ds["train"].classes
json.dump(names, open(M / "class_names.json", "w"))

# EfficientNet-B2 pretrained ImageNet (bebas data leakage dari model lama)
net = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
in_feat = net.classifier[1].in_features
net.classifier = nn.Sequential(
    nn.Dropout(p=0.45, inplace=True),
    nn.Linear(in_feat, len(names))
)
net.to(dev)

lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
hist = []

def run(split, opt=None):
    is_train = opt is not None
    net.train(is_train)
    tl = tc = n = 0
    with torch.set_grad_enabled(is_train):
        for x, y in dl[split]:
            x, y = x.to(dev), y.to(dev)
            if is_train:
                o = net(x)
                l = lossf(o, y)
                opt.zero_grad(set_to_none=True)
                l.backward()
                opt.step()
            else:
                # Tanpa TTA saat validasi agar tidak menambah beban training di CPU
                o = net(x)
                l = lossf(o, y)
            tl += l.item() * len(y)
            tc += (o.argmax(1) == y).sum().item()
            n += len(y)
    gc.collect()
    return tl / n, tc / n

best_val_acc = 0.0
for phase, ep in [(1, a.epochs1), (2, a.epochs2)]:
    # Bekukan seluruh layer fitur terlebih dahulu
    for p in net.features.parameters():
        p.requires_grad = False

    if phase == 1:
        opt = torch.optim.AdamW(net.classifier.parameters(), lr=1e-3, weight_decay=1e-2)
    else:
        # Buka hanya 3 blok terakhir features agar RAM CPU aman & tidak overfitting
        for block in net.features[-3:]:
            for p in block.parameters():
                p.requires_grad = True
        opt = torch.optim.AdamW([
            {"params": net.features[-3:].parameters(), "lr": 8e-5},
            {"params": net.classifier.parameters(), "lr": 3e-4}
        ], weight_decay=2e-2)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
    for e in range(ep):
        trl, tra = run("train", opt)
        vl, va = run("val")
        scheduler.step()
        hist.append(dict(fase=phase, epoch=len(hist) + 1, train_loss=trl, train_acc=tra, val_loss=vl, val_acc=va))
        print(f"fase{phase} ep{e+1:02d} | train_acc={tra:.3f} | val_loss={vl:.4f} val_acc={va:.3f}")
        if va >= best_val_acc:
            best_val_acc = va
            torch.save(net.state_dict(), M / "model.pt")

# Evaluasi akhir pada test set tetap menggunakan TTA (hanya jalan 1x di paling akhir)
net.load_state_dict(torch.load(M / "model.pt", map_location=dev))
net.eval()
ys, ps = [], []
with torch.no_grad():
    for x, y in dl["test"]:
        x = x.to(dev)
        o = (net(x) + net(torch.flip(x, dims=[3]))) / 2.0
        ps += o.argmax(1).cpu().tolist()
        ys += y.tolist()

rep = classification_report(ys, ps, target_names=names, output_dict=True, zero_division=0)
json.dump(hist, open(M / "history.json", "w"), indent=1)
json.dump({
    "test_acc": rep["accuracy"],
    "macro_f1": rep["macro avg"]["f1-score"],
    "report": rep,
    "confusion": confusion_matrix(ys, ps).tolist(),
    "classes": names
}, open(M / "metrics.json", "w"), indent=1)
print("\nTEST acc (dengan TTA):", round(rep["accuracy"], 4), "| macro-F1:", round(rep["macro avg"]["f1-score"], 4))