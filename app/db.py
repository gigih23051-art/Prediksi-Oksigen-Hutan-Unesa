import csv
import io
import sqlite3
from pathlib import Path
from flask import Blueprint, Response, jsonify, request

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "unesa.db"

db_bp = Blueprint("db_bp", __name__)


def get_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_tables():
    """Memastikan tabel selalu ada meski 05_init_db.py belum dijalankan."""
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS search_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            keyword TEXT NOT NULL,
            jumlah_hasil INTEGER DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            mode TEXT NOT NULL,
            kode_spesies TEXT NOT NULL,
            confidence REAL,
            dbh_cm REAL,
            riap_cm_th REAL,
            o2_kg_th REAL
        )
    """)
    conn.commit()
    conn.close()


def save_prediction_log(mode, kode_spesies, confidence=None, dbh_cm=None, riap_cm_th=None, o2_kg_th=None):
    """Fungsi aman untuk dipanggil dari /api/predict (tidak akan bikin app crash)."""
    try:
        conn = get_db()
        conn.execute("""
            INSERT INTO predictions (mode, kode_spesies, confidence, dbh_cm, riap_cm_th, o2_kg_th)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (mode, kode_spesies, confidence, dbh_cm, riap_cm_th, o2_kg_th))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"[DB Warning] Gagal menyimpan riwayat prediksi: {e}")


# --- ENDPOINT API ---

@db_bp.route("/api/log-search", methods=["POST"])
def api_log_search():
    data = request.get_json(silent=True) or {}
    keyword = str(data.get("keyword", "")).strip()
    try:
        jumlah_hasil = int(data.get("jumlah_hasil", 0))
    except (TypeError, ValueError):
        jumlah_hasil = 0

    if len(keyword) < 2:
        return jsonify({"ok": False, "msg": "Keyword terlalu pendek"}), 400

    try:
        conn = get_db()
        conn.execute(
            "INSERT INTO search_logs (keyword, jumlah_hasil) VALUES (?, ?)",
            (keyword, jumlah_hasil)
        )
        conn.commit()
        conn.close()
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@db_bp.route("/api/history")
def api_history():
    conn = get_db()
    rows = conn.execute("""
        SELECT id, created_at, mode, kode_spesies, confidence, dbh_cm, riap_cm_th, o2_kg_th
        FROM predictions
        ORDER BY created_at DESC
        LIMIT 100
    """).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@db_bp.route("/api/export-search")
def api_export_search():
    conn = get_db()
    rows = conn.execute(
        "SELECT id, created_at, keyword, jumlah_hasil FROM search_logs ORDER BY created_at DESC"
    ).fetchall()
    conn.close()

    output = io.StringIO()
    output.write("\ufeff")  # agar karakter & kolom terbaca rapi di Excel
    writer = csv.writer(output, delimiter=";")
    writer.writerow(["ID", "Waktu (UTC)", "Kata Kunci Pencarian", "Jumlah Spesies Ditemukan"])
    for r in rows:
        writer.writerow([r["id"], r["created_at"], r["keyword"], r["jumlah_hasil"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=riwayat_pencarian_unesa.csv"}
    )


@db_bp.route("/api/export-predictions")
def api_export_predictions():
    conn = get_db()
    rows = conn.execute("""
        SELECT id, created_at, mode, kode_spesies, confidence, dbh_cm, riap_cm_th, o2_kg_th
        FROM predictions
        ORDER BY created_at DESC
    """).fetchall()
    conn.close()

    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output, delimiter=";")
    writer.writerow(["ID", "Waktu (UTC)", "Mode", "Kode Spesies", "Confidence", "DBH (cm)", "Riap (cm/th)", "O2 (kg/th)"])
    for r in rows:
        writer.writerow([
            r["id"], r["created_at"], r["mode"], r["kode_spesies"],
            r["confidence"], r["dbh_cm"], r["riap_cm_th"], r["o2_kg_th"]
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=riwayat_prediksi_unesa.csv"}
    )