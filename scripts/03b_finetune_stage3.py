import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
MODELS_DIR = ROOT / "models"


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TreeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, class_to_idx: dict, transform=None):
        self.df = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        kode = str(row["kode"])
        filename = str(row["file"])
        split = str(row["split"])

        jpg_name = f"{Path(filename).stem}.jpg"
        candidates = [
            DATA_DIR / "images" / split / kode / jpg_name,
            DATA_DIR / "images" / split / kode / filename,
            DATA_DIR / split / kode / filename,
            DATA_DIR / "images" / kode / filename,
            ROOT / "data" / "images_raw" / kode / filename,
        ]
        img_path = next((p for p in candidates if p.exists()), None)
        if img_path is None:
            raise FileNotFoundError(
                f"Gambar tidak ditemukan untuk kode={kode}, file={filename}, split={split}. "
                f"Sudah dicek di: {[str(p) for p in candidates]}"
            )

        img = Image.open(img_path)
        img = ImageOps.exif_transpose(img).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return img, self.class_to_idx[kode]


def build_model(num_classes: int, dropout: float = 0.45):
    net = models.efficientnet_b2(weights=None)
    in_features = net.classifier[1].in_features
    net.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return net


@torch.no_grad()
def predict_tta4(net: nn.Module, x: torch.Tensor, img_size: int = 260) -> torch.Tensor:
    """4-View TTA: asli, hflip, center crop 90%, center crop 90% + hflip."""
    crop_size = int(round(img_size * 0.90))
    x_flip = torch.flip(x, dims=[3])
    x_crop = TF.resize(TF.center_crop(x, [crop_size, crop_size]), [img_size, img_size], antialias=True)
    x_crop_flip = torch.flip(x_crop, dims=[3])

    logits = (
        net(x)
        + net(x_flip)
        + net(x_crop)
        + net(x_crop_flip)
    ) / 4.0
    return logits


@torch.no_grad()
def evaluate(net: nn.Module, loader: DataLoader, device: torch.device, img_size: int = 260, use_tta4: bool = True):
    net.eval()
    all_preds, all_labels = [], []
    total_loss, n_samples = 0.0, 0
    criterion = nn.CrossEntropyLoss()

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = predict_tta4(net, x, img_size) if use_tta4 else net(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        n_samples += y.size(0)
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(y.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / max(n_samples, 1), acc, f1, np.array(all_labels), np.array(all_preds)


def main():
    parser = argparse.ArgumentParser(description="Stage 3 Fine-Tuning EfficientNet-B2 (Anti-Overfitting)")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=260)
    parser.add_argument("--lr-backbone", type=float, default=5e-6)
    parser.add_argument("--lr-head", type=float, default=2e-5)
    parser.add_argument("--unfreeze-all", action="store_true", help="Buka seluruh backbone (lebih cocok di GPU)")
    parser.add_argument("--resume", type=str, default=str(MODELS_DIR / "model.pt"))
    parser.add_argument("--out", type=str, default=str(MODELS_DIR / "model_stage3.pt"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    class_names = json.loads((MODELS_DIR / "class_names.json").read_text(encoding="utf-8"))
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    df = pd.read_csv(MANIFEST_PATH)
    label_col = "kode" if "kode" in df.columns else "label"
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    # Augmentasi kuat seperti 03_train.py agar tidak cepat overfitting
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.55, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.TrivialAugmentWide(),
        transforms.ToTensor(),
        norm,
        transforms.RandomErasing(p=0.25),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        norm,
    ])

    train_ds = TreeDataset(train_df, class_to_idx, transform=train_tf)
    val_ds = TreeDataset(val_df, class_to_idx, transform=eval_tf)
    test_ds = TreeDataset(test_df, class_to_idx, transform=eval_tf)

    counts = train_df[label_col].value_counts().to_dict()
    sample_weights = [1.0 / counts[lbl] for lbl in train_df[label_col]]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.bs, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=0)

    # Muat bobot model terbaik sebelumnya
    net = build_model(num_classes=len(class_names), dropout=0.45).to(device)
    state = torch.load(args.resume, map_location=device)
    net.load_state_dict(state, strict=True)
    print(f"Loaded checkpoint: {args.resume}")

    for p in net.parameters():
        p.requires_grad = False

    if args.unfreeze_all:
        for p in net.features.parameters():
            p.requires_grad = True
        backbone_params = list(net.features.parameters())
        print("Unfreezing: SELURUH net.features")
    else:
        for p in net.features[-3:].parameters():
            p.requires_grad = True
        backbone_params = list(net.features[-3:].parameters())
        print("Unfreezing: net.features[-3:]")

    for p in net.classifier.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 2e-2},
        {"params": net.classifier.parameters(), "lr": args.lr_head, "weight_decay": 2e-2},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Baseline validasi tanpa TTA agar cepat & adil
    base_val_loss, base_val_acc, base_val_f1, _, _ = evaluate(net, val_loader, device, args.img_size, use_tta4=False)
    print(f"[Baseline Tanpa TTA] val_loss={base_val_loss:.4f} val_acc={base_val_acc:.4f} val_f1={base_val_f1:.4f}")

    best_val_acc = base_val_acc
    history = []

    for epoch in range(1, args.epochs + 1):
        net.train()
        running_loss, correct, total = 0.0, 0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        scheduler.step()
        tr_loss = running_loss / max(total, 1)
        tr_acc = correct / max(total, 1)

        val_loss, val_acc, val_f1, _, _ = evaluate(net, val_loader, device, args.img_size, use_tta4=False)
        print(
            f"Ep {epoch:02d}/{args.epochs} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )

        history.append({
            "fase": 3,
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(net.state_dict(), args.out)
            print(f"  -> Simpan checkpoint terbaik baru ke {args.out} (val_acc={best_val_acc:.4f})")

    # Evaluasi akhir pada test set memakai bobot terbaik + 4-View TTA
    eval_path = args.out if os.path.exists(args.out) else args.resume
    net.load_state_dict(torch.load(eval_path, map_location=device))
    test_loss, test_acc, test_f1, y_true, y_pred = evaluate(net, test_loader, device, args.img_size, use_tta4=True)

    print(f"\n[HASIL TEST SET - STAGE 3 (4-View TTA)]")
    print(f"Akurasi Uji : {test_acc*100:.2f}%")
    print(f"Macro F1    : {test_f1*100:.2f}%")

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    (MODELS_DIR / "metrics_stage3.json").write_text(
        json.dumps({
            "classes": class_names,
            "test_acc": float(test_acc),
            "macro_f1": float(test_f1),
            "report": report,
            "confusion": cm,
        }, indent=2),
        encoding="utf-8",
    )
    (MODELS_DIR / "history_stage3.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()