import csv
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "unesa.db"
CSV_PATH = BASE_DIR / "data" / "processed" / "species_selected.csv"


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # 1. Tabel master 25 spesies
    cur.execute("""
        CREATE TABLE IF NOT EXISTS species (
            kode TEXT PRIMARY KEY,
            nama_lokal TEXT NOT NULL,
            nama_ilmiah TEXT NOT NULL,
            rho_g_cm3 REAL,
            dbh_tipikal_cm REAL,
            tambah_dbh_cm_th REAL,
            o2_kg_per_pohon_th REAL,
            jumlah_pohon_unesa INTEGER,
            o2_total_kg_th REAL
        )
    """)

    # 2. Tabel riwayat prediksi & hitung manual
    cur.execute("""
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

    # 3. Tabel riwayat pencarian (search)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS search_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            keyword TEXT NOT NULL,
            jumlah_hasil INTEGER DEFAULT 0
        )
    """)

    # Impor data CSV jika file tersedia
    if CSV_PATH.exists():
        with open(CSV_PATH, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            count = 0
            for row in reader:
                cur.execute("""
                    INSERT OR REPLACE INTO species (
                        kode, nama_lokal, nama_ilmiah, rho_g_cm3,
                        dbh_tipikal_cm, tambah_dbh_cm_th, o2_kg_per_pohon_th,
                        jumlah_pohon_unesa, o2_total_kg_th
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    row["kode"],
                    row["nama_lokal"],
                    row["nama_ilmiah"],
                    float(row["rho_g_cm3"]),
                    float(row["dbh_tipikal_cm"]),
                    float(row["tambah_dbh_cm_th"]),
                    float(row["o2_kg_per_pohon_th"]),
                    int(float(row["jumlah_pohon_unesa"])),
                    float(row["o2_total_kg_th"]),
                ))
                count += 1
        print(f"Berhasil mengimpor {count} spesies dari CSV.")
    else:
        print(f"Peringatan: CSV tidak ditemukan di {CSV_PATH}, tabel tetap dibuat.")

    conn.commit()
    conn.close()
    print(f"Database siap di: {DB_PATH}")


if __name__ == "__main__":
    init_db()