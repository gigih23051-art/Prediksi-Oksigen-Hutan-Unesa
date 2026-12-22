"""Website lokal: python app/app.py  -> http://127.0.0.1:5000  (membaca data/processed dan models/ hasil pipeline)"""
import io
import json
import math
import random
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps

from db import db_bp, ensure_tables, save_prediction_log

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
M = ROOT / "models"
IMG_SIZE = 260
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

app = Flask(__name__)
ensure_tables()
app.register_blueprint(db_bp)

_net = {}


def sp_table():
    return pd.read_csv(P / "species_selected.csv")


def agb(d, rho):
    ld = math.log(d)
    return math.exp(-1.803 + 0.976 * math.log(rho) + 2.673 * ld - 0.0299 * ld ** 2)


def o2(d, rho, dd):
    return (agb(d + dd, rho) - agb(d, rho)) * 1.24 * 0.47 * 32 / 12


def jload(p, default=None):
    return json.load(open(p, encoding="utf-8")) if Path(p).exists() else default


def get_random_samples(kode, k=4):
    """Ambil k nama file acak langsung dari folder train/<kode>."""
    folder = P / "images/train" / kode
    if not folder.exists():
        return []
    files = [
        f.name for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in ALLOWED_EXTS
    ]
    if len(files) <= k:
        random.shuffle(files)
        return files
    return random.sample(files, k)


def model():
    if "m" not in _net:
        if not (M / "model.pt").exists():
            return None
        import torch
        import torch.nn as nn
        from torchvision import models, transforms as T

        names = jload(M / "class_names.json")
        n = models.efficientnet_b2()
        n.classifier = nn.Sequential(
            nn.Dropout(p=0.45, inplace=True),
            nn.Linear(n.classifier[1].in_features, len(names)),
        )
        n.load_state_dict(torch.load(M / "model.pt", map_location="cpu", weights_only=True))
        n.eval()
        tf = T.Compose([
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        _net["m"] = (n, names, tf, torch)
    return _net["m"]


def result(row, dbh=None, riap=None):
    r = row.to_dict()
    d = float(dbh) if dbh else float(r["dbh_tipikal_cm"])
    dd = float(riap) if riap else float(r["tambah_dbh_cm_th"])
    r["dbh_dipakai_cm"] = d
    r["tambah_dbh_cm_th"] = dd
    r["o2_kg_per_pohon_th"] = round(o2(d, float(r["rho_g_cm3"]), dd), 1)
    r["o2_total_unesa_kg_th"] = round(r["o2_kg_per_pohon_th"] * int(r["jumlah_pohon_unesa"]), 1)
    return r


@app.route("/")
def index():
    h = render_template("index.html")
    h = h.replace(
        "</head>",
        "<style>#seg{display:none}#band div:nth-child(5){display:none}.mc.off{display:none}</style></head>",
        1,
    )
    return h.replace(
        '<nav id="nav"></nav>',
        '<nav id="nav"></nav><a class="home-btn" href="/kalkulator" style="text-decoration:none;text-align:center">Kalkulator O₂ →</a>',
        1,
    )


@app.route("/kalkulator")
def kalkulator():
    return render_template("kalkulator.html")


@app.route("/api/species")
def species():
    return jsonify(sp_table().to_dict("records"))


@app.route("/api/dataset")
def dataset():
    sample = {}
    train_dir = P / "images/train"
    if train_dir.exists():
        for folder in train_dir.iterdir():
            if folder.is_dir():
                sample[folder.name] = get_random_samples(folder.name, k=50)
    master_path = P / "species_master.csv"
    total_master = int(pd.read_csv(master_path).jumlah.sum()) if master_path.exists() else 0
    resp = jsonify(
        stats=jload(P / "dataset_stats.json"),
        sample=sample,
        metrics=jload(M / "metrics.json"),
        rf_metrics=None,
        history=jload(M / "history.json"),
        total_master=total_master,
    )
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/img/<kode>/<f>")
def img(kode, f):
    resp = send_from_directory(P / "images/train" / kode, f)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/predict", methods=["POST"])
def predict():
    sp = sp_table().set_index("kode")
    dbh = request.form.get("dbh") or None
    riap = request.form.get("riap") or None

    if request.form.get("manual"):
        kode = request.form["manual"]
        row = sp.loc[kode].copy()
        row["kode"] = kode
        item = dict(result(row, dbh, riap), prob=1.0, samples=get_random_samples(kode, k=3))
        save_prediction_log(
            mode="manual",
            kode_spesies=kode,
            confidence=1.0,
            dbh_cm=item.get("dbh_dipakai_cm"),
            riap_cm_th=item.get("tambah_dbh_cm_th"),
            o2_kg_th=item.get("o2_kg_per_pohon_th"),
        )
        return jsonify(top=[item])

    m = model()
    if m is None:
        return (
            jsonify(error="Model belum dilatih (jalankan scripts/03_train.py). Gunakan pilihan spesies manual dulu."),
            503,
        )

    n, names, tf, torch = m
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(request.files["image"].read()))).convert("RGB")
    im = ImageOps.fit(im, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.BICUBIC)
    x = tf(im).unsqueeze(0)
    with torch.no_grad():
        logits = (n(x) + n(torch.flip(x, dims=[3]))) / 2.0  # TTA
        pr = torch.softmax(logits, 1)[0]

    top = pr.topk(min(3, len(names)))
    pairs = [(names[i], p) for p, i in zip(top.values.tolist(), top.indices.tolist())]
    out = []
    for k, p in pairs:
        row = sp.loc[k].copy()
        row["kode"] = k
        out.append(dict(result(row, dbh, riap), prob=round(p, 4), samples=get_random_samples(k, k=3)))

    if out:
        save_prediction_log(
            mode="cnn",
            kode_spesies=out[0]["kode"],
            confidence=out[0].get("prob"),
            dbh_cm=out[0].get("dbh_dipakai_cm"),
            riap_cm_th=out[0].get("tambah_dbh_cm_th"),
            o2_kg_th=out[0].get("o2_kg_per_pohon_th"),
        )
    return jsonify(top=out)


if __name__ == "__main__":
    app.run(debug=False, port=5000)