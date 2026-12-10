"""Website lokal: python app/app.py  -> http://127.0.0.1:5000  (membaca data/processed dan models/ hasil pipeline)"""
import io, json, math
from pathlib import Path
import pandas as pd
from flask import Flask, jsonify, request, render_template, send_from_directory
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]; P = ROOT / "data/processed"; M = ROOT / "models"
ENABLE_RF = False  # True = aktifkan lagi model hibrida (CNN + Random Forest); False = hanya CNN
app = Flask(__name__); _net = {}
def sp_table(): return pd.read_csv(P / "species_selected.csv")
def agb(d, rho): ld = math.log(d); return math.exp(-1.803 + 0.976 * math.log(rho) + 2.673 * ld - 0.0299 * ld ** 2)
def o2(d, rho, dd): return (agb(d + dd, rho) - agb(d, rho)) * 1.24 * 0.47 * 32 / 12
def jload(p, default=None): return json.load(open(p)) if Path(p).exists() else default
def model():
    if "m" not in _net:
        if not (M / "model.pt").exists(): return None
        import torch, torch.nn as nn
        from torchvision import models, transforms as T
        names = jload(M / "class_names.json"); n = models.efficientnet_b0()
        n.classifier[1] = nn.Linear(n.classifier[1].in_features, len(names))
        n.load_state_dict(torch.load(M / "model.pt", map_location="cpu")); n.eval()
        tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        _net["m"] = (n, names, tf, torch)
    return _net["m"]
def rf_model():  # hibrida: EfficientNet-B0 (fitur) + Random Forest (hasil scripts/05_hybrid_rf.py)
    if "rf" not in _net:
        if not (M / "rf_model.joblib").exists(): return None
        import joblib, torch, torch.nn as nn
        from torchvision import models, transforms as T
        pk = joblib.load(M / "rf_model.joblib"); fine = pk["backbone"] == "finetuned"
        n = models.efficientnet_b0(weights=None if fine else models.EfficientNet_B0_Weights.DEFAULT)
        if fine:
            n.classifier[1] = nn.Linear(n.classifier[1].in_features, len(jload(M / "class_names.json")))
            n.load_state_dict(torch.load(M / "model.pt", map_location="cpu"))
        n.classifier = nn.Identity(); n.eval()
        tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        _net["rf"] = (pk["rf"], n, tf, torch)
    return _net["rf"]
def result(row, dbh=None):
    r = row.to_dict(); d = float(dbh) if dbh else r["dbh_tipikal_cm"]
    r["dbh_dipakai_cm"] = d; r["o2_kg_per_pohon_th"] = round(o2(d, r["rho_g_cm3"], r["tambah_dbh_cm_th"]), 1)
    r["o2_total_unesa_kg_th"] = round(r["o2_kg_per_pohon_th"] * r["jumlah_pohon_unesa"], 1); return r
@app.route("/")
def index():
    h = render_template("index.html")  # sisipkan tautan Kalkulator O2 ke menu samping
    if not ENABLE_RF:  # sembunyikan pilihan model, kartu dan angka hibrida
        h = h.replace("</head>", "<style>#seg{display:none}#band div:nth-child(5){display:none}.mc.off{display:none}</style></head>", 1)
    return h.replace('<nav id="nav"></nav>', '<nav id="nav"></nav><a class="home-btn" href="/kalkulator" style="text-decoration:none;text-align:center">Kalkulator O₂ →</a>', 1)
@app.route("/kalkulator")
def kalkulator(): return render_template("kalkulator.html")
@app.route("/api/species")
def species(): return jsonify(sp_table().to_dict("records"))
@app.route("/api/dataset")
def dataset():
    mf = P / "manifest.csv"; sample = {}
    if mf.exists():
        df = pd.read_csv(mf)
        for k, g in df[df.split == "train"].groupby("kode"): sample[k] = g.file.head(4).str.replace(r"\.\w+$", ".jpg", regex=True).tolist()
    return jsonify(stats=jload(P / "dataset_stats.json"), sample=sample, metrics=jload(M / "metrics.json"), rf_metrics=jload(M / "rf_metrics.json") if ENABLE_RF else None, history=jload(M / "history.json"),
                   total_master=int(pd.read_csv(P / "species_master.csv").jumlah.sum()))
@app.route("/img/<kode>/<f>")
def img(kode, f): return send_from_directory(P / "images/train" / kode, f)
@app.route("/api/predict", methods=["POST"])
def predict():
    sp = sp_table().set_index("kode"); dbh = request.form.get("dbh") or None
    if request.form.get("manual"):  # mode tanpa model: pilih spesies manual
        row = sp.loc[request.form["manual"]].copy(); row["kode"] = request.form["manual"]
        return jsonify(top=[dict(result(row, dbh), prob=1.0)])
    if ENABLE_RF and request.form.get("engine") == "rf":
        m = rf_model()
        if m is None: return jsonify(error="Model hibrida belum dilatih (jalankan scripts/05_hybrid_rf.py)."), 503
        rf, net, tf, torch = m; im = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
        with torch.no_grad(): f = net(tf(im).unsqueeze(0)).numpy()
        pr = rf.predict_proba(f)[0]; pairs = [(str(rf.classes_[i]), float(pr[i])) for i in pr.argsort()[::-1][:3]]
    else:
        m = model()
        if m is None: return jsonify(error="Model belum dilatih (jalankan scripts/03_train.py). Gunakan pilihan spesies manual dulu."), 503
        n, names, tf, torch = m; im = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
        with torch.no_grad(): pr = torch.softmax(n(tf(im).unsqueeze(0)), 1)[0]
        top = pr.topk(min(3, len(names))); pairs = [(names[i], p) for p, i in zip(top.values.tolist(), top.indices.tolist())]
    out = []
    for k, p in pairs:
        row = sp.loc[k].copy(); row["kode"] = k; out.append(dict(result(row, dbh), prob=round(p, 4)))
    return jsonify(top=out)
if __name__ == "__main__": app.run(debug=False, port=5000)
