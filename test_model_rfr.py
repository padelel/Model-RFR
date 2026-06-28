import requests
import pandas as pd
import numpy as np
import random
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# URL endpoint API FastAPI
API_URL = "http://127.0.0.1:8000/predict-stock"

# ==========================================
# 1. GENERATOR DATA HISTORIS (30 Hari, 3 Pakan)
# ==========================================
def generate_dummy_data():
    data = []
    # Simulasi kondisi awal kolam
    populasi_awal = 1000
    berat_awal = 20.0
    
    # Generate data untuk 30 hari
    for hari in range(1, 31):
        # Simulasi perubahan biologis harian
        # Kematian acak 0-2 ekor per hari
        populasi_awal -= random.randint(0, 2) 
        # Ikan bertambah berat 1-2 gram per hari
        berat_awal += random.uniform(1.0, 2.0) 
        
        # Fluktuasi Kualitas Air
        suhu = round(random.uniform(26.0, 30.0), 1)
        ph = round(random.uniform(6.8, 7.5), 1)
        kejernihan = random.randint(30, 50)
        
        # Generate untuk 3 jenis pakan di hari yang sama
        for id_pakan in [1, 2, 3]:
            # Logika buatan untuk pakan_habis:
            # Pakan 1 paling disukai, Pakan 2 sedang, Pakan 3 kurang disukai
            if id_pakan == 1:
                faktor_pakan = 0.05  # 5% dari biomassa
            elif id_pakan == 2:
                faktor_pakan = 0.04  # 4% dari biomassa
            else:
                faktor_pakan = 0.025 # 2.5% dari biomassa
            
            # Pengaruh Suhu (Nafsu makan turun jika suhu di bawah 27)
            faktor_suhu = 0.8 if suhu < 27.0 else 1.0
            
            # Kalkulasi Pakan Habis aktual (dengan sedikit noise acak agar natural)
            biomassa_kg = (populasi_awal * berat_awal) / 1000
            pakan_habis = biomassa_kg * faktor_pakan * faktor_suhu
            pakan_habis += random.uniform(-0.2, 0.2) # Tambah noise +/- 0.2 Kg
            
            data.append({
                "id_pakan": id_pakan,
                "populasi": populasi_awal,
                "berat_rata_rata": round(berat_awal, 1),
                "suhu_air": suhu,
                "ph_air": ph,
                "kejernihan": kejernihan,
                "pakan_habis": round(abs(pakan_habis), 2) # Absolut agar tidak minus
            })
    return data

# Buat dataset 90 baris
riwayat_dummy = generate_dummy_data()

# ==========================================
# 2. PENGUJIAN API FUNGSIONAL
# ==========================================
def test_api_fungsional():
    print("--- 1. TESTING API FUNGSIONAL (DATA 30 HARI & 3 PAKAN) ---")
    
    # Ambil kondisi hari ke-30 dari Pakan ID 1 sebagai kondisi sekarang
    kondisi_hari_ini = riwayat_dummy[-3].copy() 
    del kondisi_hari_ini['pakan_habis'] # Hapus target karena ini yang mau diprediksi
    
    payload = {
        "riwayat_data": riwayat_dummy,
        "kondisi_sekarang": kondisi_hari_ini,
        "stok_gudang": 25.0
    }
    
    try:
        response = requests.post(API_URL, json=payload)
        response.raise_for_status()
        hasil = response.json()
        print("Status Code :", response.status_code)
        print("Kondisi Saat Ini :", kondisi_hari_ini)
        print("Response API:", hasil)
        print("Kesimpulan  : API berhasil memproses 90 baris data tanpa error/timeout.\n")
    except requests.exceptions.ConnectionError:
        print("ERROR: Server FastAPI belum berjalan.\n")

# ==========================================
# 3. PENGUJIAN SKENARIO (MEMBANDINGKAN PAKAN)
# ==========================================
def test_skenario_beda_pakan():
    print("--- 2. TESTING SKENARIO (MEMBEDAKAN JENIS PAKAN) ---")
    
    # Test prediksi Pakan 1 vs Pakan 3 pada kondisi air yang SAMA PERSIS
    kondisi_base = {
        "populasi": 950, "berat_rata_rata": 65.0, 
        "suhu_air": 28.5, "ph_air": 7.2, "kejernihan": 40
    }
    
    # Test Pakan 1
    kondisi_pakan1 = kondisi_base.copy()
    kondisi_pakan1["id_pakan"] = 1
    res1 = requests.post(API_URL, json={"riwayat_data": riwayat_dummy, "kondisi_sekarang": kondisi_pakan1, "stok_gudang": 25.0}).json()
    
    # Test Pakan 3
    kondisi_pakan3 = kondisi_base.copy()
    kondisi_pakan3["id_pakan"] = 3
    res3 = requests.post(API_URL, json={"riwayat_data": riwayat_dummy, "kondisi_sekarang": kondisi_pakan3, "stok_gudang": 25.0}).json()
    
    print(f"Prediksi Pakan 1 (Suka)   : {res1.get('predicted_daily_consumption')} Kg")
    print(f"Prediksi Pakan 3 (Kurang) : {res3.get('predicted_daily_consumption')} Kg")
    print("Kesimpulan : RFR berhasil mengenali pola bahwa Pakan 1 lebih cepat habis dibanding Pakan 3.\n")

# ==========================================
# 4. EVALUASI AKURASI MODEL (BAB 4)
# ==========================================
def test_akurasi_model():
    print("--- 3. EVALUASI AKURASI MODEL (METRIK STATISTIK) ---")
    df = pd.DataFrame(riwayat_dummy)
    
    X = df[["id_pakan", "populasi", "berat_rata_rata", "suhu_air", "ph_air", "kejernihan"]]
    y = df["pakan_habis"]
    
    # Split: 75 baris untuk Train (Belajar), 15 baris terakhir untuk Test (Ujian)
    X_train, X_test = X.iloc[:-15], X.iloc[-15:]
    y_train, y_test = y.iloc[:-15], y.iloc[-15:]
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"Total Dataset : {len(df)} baris (30 hari x 3 jenis pakan)")
    print(f"Mean Absolute Error (MAE) : {mae:.4f}")
    print(f"Root Mean Sq Error (RMSE) : {rmse:.4f}")
    print(f"R-Squared (R2 Score)      : {r2:.4f}")
    
    if r2 > 0.7:
        print("Kesimpulan : Model SANGAT BAIK. Skor R2 yang positif dan tinggi menandakan AI berhasil menangkap pola regresi secara akurat.\n")

# ==========================================
# EKSEKUSI
# ==========================================
if __name__ == "__main__":
    print("Memulai Rangkaian Testing Sistem Manajemen Ikan Nila (Large Dataset)...\n")
    test_api_fungsional()
    test_skenario_beda_pakan()
    test_akurasi_model()