from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.ensemble import RandomForestRegressor

app = FastAPI(title="Nila Manager Random Forest API", version="1.0")


# 1. Struktur Data Historis (X dan Y)
class DataHistoris(BaseModel):
    populasi: int
    berat_rata_rata: float
    suhu_air: float
    ph_air: float
    kejernihan: int  # 1: Bening, 2: Agak Keruh, 3: Keruh
    pakan_habis: float  # Target (Y) - Jumlah pakan yang benar-benar habis di hari itu


# 2. Struktur Data Hari Ini (X baru)
class KondisiHariIni(BaseModel):
    populasi: int
    berat_rata_rata: float
    suhu_air: float
    ph_air: float
    kejernihan: int


# 3. Format Request JSON Utama
class RequestPrediksi(BaseModel):
    riwayat_data: List[DataHistoris]
    kondisi_sekarang: KondisiHariIni
    stok_gudang: float


@app.post("/predict-stock")
def predict_stock(data: RequestPrediksi):
    # Validasi: Random Forest butuh sampel data untuk membuat pohon keputusan
    if len(data.riwayat_data) < 5:
        raise HTTPException(
            status_code=400,
            detail="Minimal butuh 5 hari riwayat pencatatan untuk membentuk model algoritma.",
        )

    if data.stok_gudang <= 0:
        return {
            "predicted_daily_consumption": 0,
            "estimated_days_left": 0,
            "status": "Habis",
        }

    # --- TAHAP 1: PERSIAPAN DATA ---
    # Ubah list JSON menjadi Pandas DataFrame agar mudah dibaca scikit-learn
    df_history = pd.DataFrame([vars(record) for record in data.riwayat_data])

    # Pisahkan Variabel Independen (X) dan Variabel Dependen/Target (y)
    X_train = df_history[
        ["populasi", "berat_rata_rata", "suhu_air", "ph_air", "kejernihan"]
    ]
    y_train = df_history["pakan_habis"]

    # --- TAHAP 2: TRAINING MODEL ON-THE-FLY ---
    # Inisialisasi Random Forest dengan 100 pohon keputusan
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    # --- TAHAP 3: PREDIKSI ---
    # Ambil kondisi hari ini dari request
    X_test = pd.DataFrame([vars(data.kondisi_sekarang)])

    # Lakukan prediksi kebutuhan pakan untuk besok
    prediksi_besok = rf_model.predict(X_test)[0]

    # Keamanan komputasi: pastikan tidak ada hasil negatif
    if prediksi_besok <= 0.1:
        prediksi_besok = 0.1

    # --- TAHAP 4: KALKULASI LOGISTIK ---
    sisa_hari = int(data.stok_gudang / prediksi_besok)

    # Penentuan Status Peringatan Dini
    if sisa_hari <= 3:
        status = "Kritis"
    elif sisa_hari <= 7:
        status = "Waspada"
    else:
        status = "Aman"

    return {
        "predicted_daily_consumption": round(prediksi_besok, 2),
        "estimated_days_left": sisa_hari,
        "status": status,
    }

# --- Blok evaluasi model, hanya berjalan saat script dieksekusi langsung ---
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

    print("\n=== Evaluasi Model Random Forest (Testing Lokal) ===")

    # Data dummy (Sesuai permintaan: TIDAK DIUBAH)
    data = [
        {
            "populasi": 1000,
            "berat_rata_rata": 200,
            "suhu_air": 28,
            "ph_air": 7,
            "kejernihan": 1,
            "pakan_habis": 5.0,
        },
        {
            "populasi": 950,
            "berat_rata_rata": 210,
            "suhu_air": 27,
            "ph_air": 7.2,
            "kejernihan": 2,
            "pakan_habis": 4.8,
        },
        {
            "populasi": 980,
            "berat_rata_rata": 205,
            "suhu_air": 28,
            "ph_air": 7.1,
            "kejernihan": 1,
            "pakan_habis": 5.1,
        },
        {
            "populasi": 970,
            "berat_rata_rata": 208,
            "suhu_air": 27.5,
            "ph_air": 7.0,
            "kejernihan": 2,
            "pakan_habis": 4.9,
        },
        {
            "populasi": 960,
            "berat_rata_rata": 207,
            "suhu_air": 28,
            "ph_air": 7.3,
            "kejernihan": 1,
            "pakan_habis": 5.2,
        },
    ]

    df = pd.DataFrame(data)
    X = df[["populasi", "berat_rata_rata", "suhu_air", "ph_air", "kejernihan"]]
    y = df["pakan_habis"]

    # Training Model (Tambahkan oob_score=True untuk validasi internal tanpa perlu split data)
    model = RandomForestRegressor(n_estimators=100, random_state=42, oob_score=True)
    model.fit(X, y)

    # Prediksi menggunakan data yang sama untuk melihat performa training
    y_pred = model.predict(X)

    # Kalkulasi Metrik Evaluasi
    oob_score = model.oob_score_
    mae = mean_absolute_error(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    # Cetak Metrik Evaluasi
    print("Out-of-Bag (OOB) Score   :", round(oob_score, 4))
    print("MAE (Mean Absolute Error):", round(mae, 4))
    print("MSE (Mean Squared Error) :", round(mse, 4))
    print("R2 Score (Akurasi Train) :", round(r2, 4))
    print("===============================================\n")

    # ==========================================
    # VISUALISASI HASIL PREDIKSI (MATPLOTLIB)
    # ==========================================
    # Perlebar kanvas untuk menampung 3 grafik
    plt.figure(figsize=(18, 5))

    # Plot 1: Grafik Garis (Melihat Tren Aktual vs Prediksi per Hari)
    plt.subplot(1, 3, 1)
    plt.plot(range(1, len(y) + 1), y, marker="o", label="Aktual (Real)", color="blue")
    plt.plot(
        range(1, len(y_pred) + 1),
        y_pred,
        marker="x",
        linestyle="--",
        label="Prediksi (Model)",
        color="red",
    )
    plt.title("Tren Konsumsi: Aktual vs Prediksi")
    plt.xlabel("Data Hari ke-")
    plt.ylabel("Pakan Habis (kg)")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.7)

    # Plot 2: Scatter Plot (Melihat Sebaran Error / Kesesuaian Prediksi)
    plt.subplot(1, 3, 2)
    plt.scatter(y, y_pred, color="green", zorder=5)
    # Membuat garis diagonal referensi
    plt.plot(
        [min(y), max(y)],
        [min(y), max(y)],
        linestyle="--",
        color="gray",
        label="Garis Ideal (100% Akurat)",
    )
    plt.title("Sebaran Akurasi Prediksi")
    plt.xlabel("Nilai Pakan Aktual (kg)")
    plt.ylabel("Nilai Pakan Prediksi (kg)")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.7)

    # Plot 3: Feature Importance (Grafik Tambahan)
    plt.subplot(1, 3, 3)
    importances = model.feature_importances_
    features = X.columns
    # Mengurutkan fitur dari yang dampaknya terkecil ke terbesar
    indices = np.argsort(importances)
    
    plt.barh(range(len(indices)), importances[indices], color="purple", align="center")
    plt.yticks(range(len(indices)), [features[i] for i in indices])
    plt.title("Feature Importance (Pengaruh Variabel)")
    plt.xlabel("Tingkat Signifikansi")
    plt.grid(True, linestyle=":", alpha=0.7, axis="x")

    # Tampilkan jendela grafik
    plt.tight_layout()
    plt.show()