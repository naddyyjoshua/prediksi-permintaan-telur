from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data_telur_peternakan_A.xlsx"
MODEL_DIR = BASE_DIR / "model"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = MODEL_DIR / "model_permintaan_telur.joblib"
METADATA_PATH = MODEL_DIR / "metadata_model.json"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "Permintaan_Aktual"
NUMERIC_FEATURES = [
    "Produksi_Telur",
    "Stok_Awal",
    "Harga_per_kg",
    "Bulan",
    "Akhir_Pekan",
]
CATEGORICAL_FEATURES = [
    "Hari",
    "Ada_Event",
    "Jenis_Event",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_and_prepare_data(path: Path) -> pd.DataFrame:
    """Membaca Excel, membersihkan data, dan membuat fitur turunan."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")

    data = pd.read_excel(path, sheet_name="Dataset_100_Hari")
    data.columns = [str(col).strip() for col in data.columns]

    required = {
        "Tanggal", "Hari", "Produksi_Telur", "Stok_Awal",
        "Harga_per_kg", "Ada_Event", "Jenis_Event", TARGET,
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Kolom wajib belum tersedia: {sorted(missing)}")

    data["Tanggal"] = pd.to_datetime(data["Tanggal"], errors="coerce")
    data = data.drop_duplicates().dropna(subset=["Tanggal", TARGET]).copy()

    numeric_source = ["Produksi_Telur", "Stok_Awal", "Harga_per_kg", TARGET]
    for column in numeric_source:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["Hari"] = data["Hari"].fillna("Tidak Diketahui").astype(str).str.strip()
    data["Ada_Event"] = data["Ada_Event"].fillna("Tidak").astype(str).str.strip()
    data["Jenis_Event"] = data["Jenis_Event"].fillna("Tidak Ada").astype(str).str.strip()

    data["Bulan"] = data["Tanggal"].dt.month.astype(int)
    data["Akhir_Pekan"] = (data["Tanggal"].dt.dayofweek >= 5).astype(int)

    data = data.sort_values("Tanggal").reset_index(drop=True)
    return data


def build_pipeline() -> Pipeline:
    """Membuat preprocessing dan model Random Forest Regression."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    regressor = RandomForestRegressor(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1,
    )

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", regressor),
    ])


def calculate_mape(actual, prediction) -> float:
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    non_zero = actual != 0
    return float(np.mean(np.abs((actual[non_zero] - prediction[non_zero]) / actual[non_zero])) * 100)


def save_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    feature_names = [
        name.replace("numeric__", "").replace("categorical__", "")
        for name in feature_names
    ]

    importance_df = pd.DataFrame({
        "Fitur": feature_names,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return importance_df


def main():
    data = load_and_prepare_data(DATA_PATH)
    X = data[FEATURES]
    y = data[TARGET]

    if len(data) < 30:
        raise ValueError("Dataset terlalu sedikit. Gunakan minimal 30 baris data.")

    # Split kronologis: 80% data awal untuk training, 20% data terakhir untuk testing.
    split_index = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    prediction = pipeline.predict(X_test)

    mae = float(mean_absolute_error(y_test, prediction))
    rmse = float(np.sqrt(mean_squared_error(y_test, prediction)))
    r2 = float(r2_score(y_test, prediction))
    mape = calculate_mape(y_test, prediction)

    # Cross-validation khusus data berurutan.
    time_split = TimeSeriesSplit(n_splits=4)
    cv_mae_scores = -cross_val_score(
        build_pipeline(),
        X,
        y,
        cv=time_split,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )

    joblib.dump(pipeline, MODEL_PATH)

    test_result = data.iloc[split_index:][[
        "Tanggal", "Hari", "Jenis_Event", TARGET
    ]].copy()
    test_result["Prediksi_Permintaan"] = np.rint(prediction).astype(int)
    test_result["Selisih_Absolut"] = np.abs(
        test_result[TARGET] - test_result["Prediksi_Permintaan"]
    )
    test_result.to_csv(
        OUTPUT_DIR / "prediksi_data_uji.csv",
        index=False,
        encoding="utf-8-sig",
    )

    evaluation_df = pd.DataFrame([
        {"Metrik": "MAE", "Nilai": mae, "Keterangan": "Rata-rata kesalahan absolut dalam jumlah butir telur."},
        {"Metrik": "RMSE", "Nilai": rmse, "Keterangan": "Kesalahan yang memberi penalti lebih besar pada error tinggi."},
        {"Metrik": "R-Squared", "Nilai": r2, "Keterangan": "Kemampuan model menjelaskan variasi target."},
        {"Metrik": "MAPE (%)", "Nilai": mape, "Keterangan": "Rata-rata persentase kesalahan prediksi."},
        {"Metrik": "CV MAE Rata-rata", "Nilai": float(cv_mae_scores.mean()), "Keterangan": "Rata-rata MAE dari TimeSeriesSplit 5 lipatan."},
    ])
    evaluation_df.to_csv(
        OUTPUT_DIR / "hasil_evaluasi.csv",
        index=False,
        encoding="utf-8-sig",
    )

    importance_df = save_feature_importance(pipeline)

    metadata = {
        "judul": "Prediksi Permintaan Telur Harian Peternakan A",
        "model": "RandomForestRegressor",
        "target": TARGET,
        "jumlah_data": int(len(data)),
        "tanggal_awal": data["Tanggal"].min().strftime("%Y-%m-%d"),
        "tanggal_akhir": data["Tanggal"].max().strftime("%Y-%m-%d"),
        "split_training": int(len(X_train)),
        "split_testing": int(len(X_test)),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "features": FEATURES,
        "event_categories": sorted(data["Jenis_Event"].dropna().unique().tolist()),
        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape_percent": mape,
            "cv_mae_mean": float(cv_mae_scores.mean()),
            "cv_mae_std": float(cv_mae_scores.std()),
        },
        "catatan": (
            "Dataset merupakan data sintetis 100 hari berdasarkan kondisi Peternakan A. "
            "Untuk implementasi nyata, model perlu dilatih ulang menggunakan data lapangan."
        ),
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Grafik aktual vs prediksi.
    plt.figure(figsize=(11, 5))
    plt.plot(test_result["Tanggal"], test_result[TARGET], marker="o", label="Aktual")
    plt.plot(test_result["Tanggal"], test_result["Prediksi_Permintaan"], marker="o", label="Prediksi")
    plt.title("Perbandingan Permintaan Aktual dan Prediksi pada Data Uji")
    plt.xlabel("Tanggal")
    plt.ylabel("Jumlah Telur")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "grafik_prediksi.png", dpi=160)
    plt.close()

    print("Training berhasil.")
    print(f"Jumlah data       : {len(data)}")
    print(f"Training / testing: {len(X_train)} / {len(X_test)}")
    print(f"MAE               : {mae:.2f} butir")
    print(f"RMSE              : {rmse:.2f} butir")
    print(f"R-Squared         : {r2:.4f}")
    print(f"MAPE              : {mape:.2f}%")
    print(f"CV MAE rata-rata  : {cv_mae_scores.mean():.2f} butir")
    print(f"Model tersimpan   : {MODEL_PATH}")
    print("\nLima fitur terpenting:")
    print(importance_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
