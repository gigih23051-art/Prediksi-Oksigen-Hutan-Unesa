import csv
import json
import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("docs", exist_ok=True)

with open("models/metrics.json", "r", encoding="utf-8") as f:
    m = json.load(f)

classes = m["classes"]
cf = np.array(m["confusion"], dtype=int)
total_uji = int(cf.sum())

# Ambil nama lokal spesies dari species_selected.csv agar label sumbu lengkap
nama_lokal = {}
csv_path = os.path.join("data", "processed", "species_selected.csv")
if os.path.exists(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            kode = row.get("kode", "").strip()
            nama = row.get("nama_lokal", "").strip()
            if kode and nama:
                nama_lokal[kode] = nama

labels_y = [f"{c} - {nama_lokal[c]}" if c in nama_lokal else c for c in classes]
labels_x = [f"{c}\n{nama_lokal[c]}" if c in nama_lokal else c for c in classes]

# 1. Confusion Matrix (dengan angka di setiap sel)
fig, ax = plt.subplots(figsize=(15, 13))
im = ax.imshow(cf, cmap="Blues", aspect="equal", vmin=0, vmax=cf.max())

# Colorbar di kanan
cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cbar.set_label("Jumlah Citra (Prediksi)", fontsize=11)

# Label sumbu X & Y
ax.set_xticks(np.arange(len(classes)))
ax.set_yticks(np.arange(len(classes)))
ax.set_xticklabels(labels_x, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(labels_y, fontsize=8.5)

# Garis tipis antar sel
ax.set_xticks(np.arange(-0.5, len(classes), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(classes), 1), minor=True)
ax.grid(which="minor", color="#e6edf5", linestyle="-", linewidth=0.8)
ax.tick_params(which="minor", bottom=False, left=False)

# Tulis angka jumlah citra di dalam setiap sel
thresh = cf.max() * 0.5
for i in range(cf.shape[0]):
    for j in range(cf.shape[1]):
        val = cf[i, j]
        if val == 0:
            txt_color = "#c5d1df"
        elif val > thresh:
            txt_color = "white"
        else:
            txt_color = "#1b263b"
        ax.text(
            j, i, str(val),
            ha="center", va="center",
            color=txt_color,
            fontsize=8,
            fontweight="bold" if i == j else "normal"
        )

ax.set_xlabel("Spesies Hasil Prediksi (Predicted Class)", fontsize=11, fontweight="bold", labelpad=10)
ax.set_ylabel("Spesies Sebenarnya (True Class / Ground Truth)", fontsize=11, fontweight="bold", labelpad=10)
ax.set_title(
    "CONFUSION MATRIX — EVALUASI MODEL EFFICIENTNET-B2 (TTA)\n"
    "Klasifikasi 25 Spesies Pohon Hutan Kampus UNESA\n"
    f"Akurasi Pengujian: {m['test_acc']*100:.2f}% | Macro F1-Score: {m['macro_f1']*100:.2f}% | "
    f"Total Data Uji: {total_uji:,} Citra".replace(",", "."),
    fontsize=12.5, fontweight="bold", pad=16
)

plt.tight_layout()
plt.savefig("docs/confusion_matrix.png", dpi=200, bbox_inches="tight")
plt.close()

# 2. F1-Score per Spesies
items = sorted(
    [(f"{c} - {nama_lokal.get(c, c)}", m["report"][c]["f1-score"]) for c in classes],
    key=lambda x: x[1]
)
f1_labels, f1_vals = zip(*items)
plt.figure(figsize=(10, 8))
colors = ["#d9534f" if v < 0.7 else "#1f6b4a" for v in f1_vals]
bars = plt.barh(f1_labels, f1_vals, color=colors)
plt.xlim(0, 1.05)
plt.axvline(m["macro_f1"], color="#0d788b", linestyle="--", label=f"Macro F1 ({m['macro_f1']:.2f})")
for bar, v in zip(bars, f1_vals):
    plt.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=8)
plt.xlabel("F1-Score")
plt.title("F1-Score per Spesies (25 Kelas)")
plt.legend()
plt.tight_layout()
plt.savefig("docs/f1_per_species.png", dpi=180, bbox_inches="tight")
plt.close()

# 3. Kurva Training (jika history.json ada)
if os.path.exists("models/history.json"):
    with open("models/history.json", "r", encoding="utf-8") as f:
        h = json.load(f)
    ep = range(1, len(h) + 1)
    plt.figure(figsize=(9, 4.5))
    plt.plot(ep, [r["train_acc"] * 100 for r in h], label="Train Acc", color="#8c5828", lw=2)
    plt.plot(ep, [r["val_acc"] * 100 for r in h], label="Val Acc", color="#1f6b4a", lw=2.5)
    plt.xlabel("Epoch")
    plt.ylabel("Akurasi (%)")
    plt.title("Kurva Pembelajaran CNN EfficientNet-B2")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("docs/training_curve.png", dpi=180, bbox_inches="tight")
    plt.close()

print("Selesai! Semua gambar evaluasi terbaru tersimpan di folder docs/")