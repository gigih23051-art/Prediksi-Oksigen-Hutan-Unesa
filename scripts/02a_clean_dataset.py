"""Langkah 2a (Opsional): Audit & cleaning dataset mentah secara aman.
Default mode: DRY-RUN (hanya membuat laporan CSV tanpa memindahkan file).

Contoh penggunaan:
  1. Cek dulu laporannya (aman, tidak mengubah file):
     python scripts/02a_clean_dataset.py --use-model

  2. Terapkan pemindahan foto bermasalah kualitas ke folder karantina:
     python scripts/02a_clean_dataset.py --apply

  3. Terapkan pemindahan + tandai dugaan salah label ke folder review terpisah:
     python scripts/02a_clean_dataset.py --use-model --apply
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "images_raw"
QUAR_DIR = ROOT / "data" / "images_quarantine"
REPORT_PATH = ROOT / "data" / "processed" / "cleaning_report.csv"
MODELS_DIR = ROOT / "models"


def ahash_bits(im: Image.Image) -> np.ndarray:
    """Perceptual average hash 8x8 dalam bentuk array boolean."""
    g = np.asarray(im.convert("L").resize((8, 8)), dtype=np.float32)
    return (g > g.mean()).flatten()


def sharpness_score(im: Image.Image) -> float:
    """Skor ketajaman berbasis varians gradien."""
    g = np.asarray(im.convert("L").resize((256, 256)), dtype=np.float32)
    return float(np.var(np.diff(g, axis=0)) + np.var(np.diff(g, axis=1)))


def brightness_contrast(im: Image.Image):
    """Hitung rata-rata kecerahan dan standar deviasi kontras."""
    g = np.asarray(im.convert("L").resize((128, 128)), dtype=np.float32)
    return float(g.mean()), float(g.std())


def load_model(device):
    import torch
    import torch.nn as nn
    from torchvision import models, transforms as T

    names = json.loads((MODELS_DIR / "class_names.json").read_text(encoding="utf-8"))
    net = models.efficientnet_b2(weights=None)
    net.classifier = nn.Sequential(
        nn.Dropout(p=0.45, inplace=True),
        nn.Linear(net.classifier[1].in_features, len(names)),
    )
    net.load_state_dict(torch.load(MODELS_DIR / "model.pt", map_location=device))
    net.to(device).eval()

    tf = T.Compose([
        T.Resize((260, 260)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return net, names, tf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="Pindahkan file bermasalah ke data/images_quarantine/")
    ap.add_argument("--use-model", action="store_true", help="Tandai dugaan salah label menggunakan models/model.pt")
    ap.add_argument("--min-side", type=int, default=200, help="Resolusi sisi terpendek minimum (px)")
    ap.add_argument("--max-ratio", type=float, default=2.5, help="Batas rasio lebar/tinggi ekstrem")
    ap.add_argument("--blur-thresh", type=float, default=35.0, help="Batas minimum ketajaman")
    ap.add_argument("--min-bright", type=float, default=30.0, help="Batas terlalu gelap (0-255)")
    ap.add_argument("--max-bright", type=float, default=225.0, help="Batas terlalu terang/silau (0-255)")
    ap.add_argument("--min-contrast", type=float, default=22.0, help="Batas kontras terlalu datar")
    ap.add_argument("--dup-dist", type=int, default=4, help="Maks jarak Hamming untuk near-duplicate (0-64)")
    ap.add_argument("--suspect-conf", type=float, default=0.88, help="Confidence model untuk menandai dugaan salah label")
    args = ap.parse_args()

    if not RAW_DIR.exists():
        raise SystemExit(f"Folder tidak ditemukan: {RAW_DIR}")

    device = "cpu"
    net = names = tf = None
    if args.use_model:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net, names, tf = load_model(device)
        print(f"Model dimuat untuk audit label (device={device})")

    # Simpan hash per kelas agar cepat & fokus deteksi duplikat dalam satu spesies
    seen_hashes = {}
    records = []
    stats = {}

    for cdir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir() and p.name.startswith("S")):
        kode = cdir.name
        seen_hashes[kode] = []
        files = sorted(f for f in cdir.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        print(f"Memeriksa {kode}: {len(files)} foto...")

        for f in files:
            reason = None
            pred_kode = ""
            pred_conf = 0.0
            w = h = 0
            sharp = bright = contrast = 0.0

            try:
                im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
                w, h = im.size
            except Exception:
                reason = "rusak"
                im = None

            if reason is None:
                min_s, max_s = min(w, h), max(w, h)
                if min_s < args.min_side:
                    reason = "kecil"
                elif (max_s / max(min_s, 1)) > args.max_ratio:
                    reason = "rasio_ekstrem"
                else:
                    sharp = sharpness_score(im)
                    bright, contrast = brightness_contrast(im)
                    if sharp < args.blur_thresh:
                        reason = "blur"
                    elif bright < args.min_bright:
                        reason = "terlalu_gelap"
                    elif bright > args.max_bright:
                        reason = "terlalu_terang"
                    elif contrast < args.min_contrast:
                        reason = "kontras_rendah"

            if reason is None:
                h_bits = ahash_bits(im)
                is_dup = any(int(np.count_nonzero(h_bits != prev)) <= args.dup_dist for prev in seen_hashes[kode])
                if is_dup:
                    reason = "duplikat_mirip"
                else:
                    seen_hashes[kode].append(h_bits)

            # Audit dugaan salah label (hanya untuk foto yang lolos cek kualitas)
            if reason is None and args.use_model and kode in names:
                import torch
                with torch.no_grad():
                    x = tf(im).unsqueeze(0).to(device)
                    probs = torch.softmax((net(x) + net(torch.flip(x, dims=[3]))) / 2.0, dim=1)[0]
                    conf, idx = probs.max(0)
                    pred_kode = names[idx.item()]
                    pred_conf = float(conf.item())
                if pred_kode != kode and pred_conf >= args.suspect_conf:
                    reason = "cek_salah_label"

            if reason:
                stats[reason] = stats.get(reason, 0) + 1
                records.append({
                    "kode": kode,
                    "file": f.name,
                    "alasan": reason,
                    "w": w,
                    "h": h,
                    "sharpness": round(sharp, 1),
                    "brightness": round(bright, 1),
                    "contrast": round(contrast, 1),
                    "prediksi_model": pred_kode,
                    "confidence": round(pred_conf, 3),
                })

                if args.apply:
                    dest_dir = QUAR_DIR / reason / kode
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(f), str(dest_dir / f.name))

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(REPORT_PATH, index=False)

    mode = "APPLY (FILE DIPINDAHKAN)" if args.apply else "DRY-RUN (HANYA LAPORAN)"
    print(f"\n=== RINGKASAN CLEANING [{mode}] ===")
    if not stats:
        print("Tidak ada foto bermasalah yang ditemukan.")
    else:
        for k, v in sorted(stats.items(), key=lambda x: -x[1]):
            print(f"  - {k:16s}: {v} foto")
        print(f"Total ditandai : {len(records)} foto")
    print(f"Laporan disimpan ke: {REPORT_PATH}")
    if args.apply:
        print(f"File yang dipindah ada di: {QUAR_DIR} (bisa dikembalikan kapan saja)")


if __name__ == "__main__":
    main()