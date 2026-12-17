# Prediksi Permintaan Telur Harian Peternakan A

Project ini merupakan aplikasi web berbasis **Streamlit** untuk memprediksi jumlah permintaan telur harian menggunakan **Random Forest Regression**.

## Gambaran Project

- Studi kasus: Peternakan A.
- Jumlah ayam petelur: sekitar 65.000 ekor.
- Produksi simulasi: stabil sekitar 5.600 butir per hari.
- Dataset: 100 hari, 1 Januari 2026 sampai 10 April 2026.
- Target model: `Permintaan_Aktual`.
- Input utama: tanggal, hari, produksi, stok awal, harga per kg, ada event, dan jenis event.
- Output: prediksi permintaan, estimasi telur terjual, stok akhir, dan potensi kekurangan stok.

> Penting: dataset merupakan data sintetis berdasarkan informasi awal. Data ini cocok untuk demo tugas, tetapi belum boleh dianggap sebagai data operasional asli.

## Struktur Folder

```text
Prediksi_Permintaan_Telur_Peternakan_A/
├── app.py
├── train_model.py
├── requirements.txt
├── JALANKAN_APLIKASI.bat
├── README.md
├── LAPORAN_RINGKAS.md
├── data/
│   ├── data_telur_peternakan_A.xlsx
│   └── data_telur_peternakan_A.csv
├── model/
│   ├── model_permintaan_telur.joblib
│   └── metadata_model.json
└── output/
    ├── hasil_evaluasi.csv
    ├── prediksi_data_uji.csv
    ├── feature_importance.csv
    └── grafik_prediksi.png
```

## Cara Menjalankan di Windows

### Cara paling mudah

Klik dua kali file:

```text
JALANKAN_APLIKASI.bat
```

File tersebut akan memasang library, melatih ulang model, lalu membuka aplikasi web.

### Cara manual melalui PowerShell

Masuk ke folder project:

```powershell
cd "lokasi\Prediksi_Permintaan_Telur_Peternakan_A"
```

Buat virtual environment:

```powershell
py -m venv .venv
```

Aktifkan:

```powershell
.venv\Scripts\activate
```

Pasang library:

```powershell
py -m pip install -r requirements.txt
```

Latih model:

```powershell
py train_model.py
```

Jalankan web:

```powershell
py -m streamlit run app.py
```

Browser biasanya terbuka otomatis pada alamat lokal Streamlit.

## Mengapa Menggunakan Regresi?

Output yang diprediksi berupa angka, yaitu jumlah permintaan telur. Oleh sebab itu, task yang tepat adalah regresi. Random Forest yang digunakan adalah `RandomForestRegressor`, bukan model klasifikasi.

## Evaluasi yang Digunakan

Karena project menggunakan regresi, metrik yang tepat adalah:

- MAE
- RMSE
- R-Squared
- MAPE
- TimeSeriesSplit cross-validation

Accuracy, precision, recall, F1-score, dan confusion matrix tidak digunakan karena metrik tersebut ditujukan untuk klasifikasi.

## Mengganti dengan Data Lapangan

1. Buka `data/data_telur_peternakan_A.xlsx`.
2. Pertahankan nama kolom.
3. Tambahkan atau ganti baris dengan data nyata.
4. Jalankan kembali:

```powershell
py train_model.py
```

5. Buka kembali aplikasi Streamlit.

Semakin panjang dan representatif data lapangan, semakin layak model digunakan untuk membantu keputusan operasional.
