from typing import List
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.ensemble import RandomForestRegressor

app = FastAPI(title="Nila Manager Random Forest API", version="1.1")

# 1. Struktur Data Historis (X dan Y)
class DataHistoris(BaseModel):
    id_pakan: int        # TAMBAHAN BARU: Identifikasi jenis pakan (misal: 1=Pelet A, 2=Pelet B)
    populasi: int
    berat_rata_rata: float
    suhu_air: float
    ph_air: float
    kejernihan: int  
    pakan_habis: float   # Target (Y)


# 2. Struktur Data Hari Ini (X baru)
class KondisiHariIni(BaseModel):
    id_pakan: int        # TAMBAHAN BARU: Pakan apa yang mau diprediksi hari ini?
    populasi: int
    berat_rata_rata: float
    suhu_air: float
    ph_air: float
    kejernihan: int


# 3. Format Request JSON Utama
class RequestPrediksi(BaseModel):
    riwayat_data: List[DataHistoris]
    kondisi_sekarang: KondisiHariIni
    stok_gudang: float   # Stok spesifik untuk id_pakan yang sedang dicek


@app.post("/predict-stock")
def predict_stock(data: RequestPrediksi):
    if len(data.riwayat_data) < 5:
        raise HTTPException(
            status_code=400,
            detail="Minimal butuh 5 hari riwayat pencatatan untuk membentuk model algoritma.",
        )

    if data.stok_gudang <= 0:
        return {
            "id_pakan_diprediksi": data.kondisi_sekarang.id_pakan,
            "predicted_daily_consumption": 0,
            "estimated_days_left": 0,
            "status": "Habis",
        }

    # --- TAHAP 1: PERSIAPAN DATA ---
    df_history = pd.DataFrame([vars(record) for record in data.riwayat_data])

    # TAMBAHAN BARU: Masukkan 'id_pakan' ke dalam Variabel Independen (X)
    X_train = df_history[
        ["id_pakan", "populasi", "berat_rata_rata", "suhu_air", "ph_air", "kejernihan"]
    ]
    y_train = df_history["pakan_habis"]

    # --- TAHAP 2: TRAINING MODEL ON-THE-FLY ---
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    # --- TAHAP 3: PREDIKSI UNTUK PAKAN SPESIFIK ---
    X_test = pd.DataFrame([vars(data.kondisi_sekarang)])

    prediksi_besok = rf_model.predict(X_test)[0]

    if prediksi_besok <= 0.1:
        prediksi_besok = 0.1

    # --- TAHAP 4: KALKULASI LOGISTIK ---
    sisa_hari = int(data.stok_gudang / prediksi_besok)

    if sisa_hari <= 3:
        status = "Kritis"
    elif sisa_hari <= 7:
        status = "Waspada"
    else:
        status = "Aman"

    return {
        "id_pakan_diprediksi": data.kondisi_sekarang.id_pakan, # Memberi tahu front-end ini hasil untuk pakan apa
        "predicted_daily_consumption": round(prediksi_besok, 2),
        "estimated_days_left": sisa_hari,
        "status": status,
    }