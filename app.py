from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# KONFIGURASI PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data_telur_peternakan_A.xlsx"
MODEL_PATH = BASE_DIR / "model" / "model_permintaan_telur.joblib"
METADATA_PATH = BASE_DIR / "model" / "metadata_model.json"
PREDICTION_RESULT_PATH = BASE_DIR / "output" / "prediksi_data_uji.csv"
IMPORTANCE_PATH = BASE_DIR / "output" / "feature_importance.csv"

HARI_MAP = {
    0: "Senin",
    1: "Selasa",
    2: "Rabu",
    3: "Kamis",
    4: "Jumat",
    5: "Sabtu",
    6: "Minggu",
}

EVENT_OPTIONS = [
    "Tidak Ada",
    "Tahun Baru",
    "Isra Mikraj",
    "Imlek",
    "Ramadan",
    "Menjelang Lebaran",
    "Lebaran",
    "Nyepi & Menjelang Lebaran",
    "Paskah",
    "Pasar Murah",
    "Hajatan Besar",
    "Promo Distributor",
]


# ============================================================
# KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Sistem Prediksi Permintaan Telur Harian",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLE TAMPILAN
# ============================================================

st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1280px;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #1E3A8A 58%, #3B82F6 140%);
        }

        section[data-testid="stSidebar"] * {
            color: #FFFFFF;
        }

        .side-brand {
            padding: 18px 16px 16px 16px;
            border-radius: 22px;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            margin-bottom: 20px;
        }

        .side-brand h2 {
            margin: 0;
            font-size: 22px;
            line-height: 1.2;
            color: #FFFFFF;
        }

        .side-brand p {
            margin: 10px 0 0 0;
            font-size: 13px;
            line-height: 1.55;
            opacity: 0.92;
            color: #EAF2FF;
        }

        .hero {
            padding: 28px 32px;
            border-radius: 28px;
            background:
                radial-gradient(circle at top right, rgba(147, 197, 253, 0.36), transparent 30%),
                linear-gradient(135deg, #0F172A 0%, #1D4ED8 58%, #60A5FA 150%);
            color: white;
            margin-bottom: 22px;
            box-shadow: 0 16px 38px rgba(15, 23, 42, 0.18);
            border: 1px solid rgba(255,255,255,0.12);
        }

        .hero .badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.18);
            padding: 7px 12px;
            border-radius: 999px;
            font-size: 13px;
            margin-bottom: 14px;
            letter-spacing: .2px;
            color: #FFFFFF;
        }

        .hero h1 {
            margin: 0 0 8px 0;
            font-size: 36px;
            line-height: 1.1;
            color: white;
        }

        .hero p {
            margin: 0;
            max-width: 850px;
            font-size: 16px;
            line-height: 1.55;
            opacity: .94;
            color: #F8FAFC;
        }

        .section-title {
            font-size: 22px;
            font-weight: 800;
            margin: 20px 0 12px 0;
            color: #0F172A;
        }

        .soft-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 22px;
            padding: 20px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06);
            height: 100%;
        }

        .soft-card h3 {
            margin-top: 0;
            margin-bottom: 10px;
            color: #1E3A8A;
        }

        .soft-card p, .soft-card li {
            color: #334155;
            font-size: 15px;
            line-height: 1.6;
        }

        .metric-card {
            background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
            border: 1px solid #E2E8F0;
            border-radius: 22px;
            padding: 18px 20px;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.06);
            min-height: 126px;
        }

        .metric-card .label {
            font-size: 14px;
            font-weight: 700;
            color: #64748B;
            margin-bottom: 8px;
        }

        .metric-card .value {
            font-size: 32px;
            line-height: 1.05;
            font-weight: 850;
            color: #0F172A;
            margin-bottom: 8px;
        }

        .metric-card .caption {
            font-size: 13px;
            color: #64748B;
            line-height: 1.35;
        }

        .result-card {
            background: #FFFFFF;
            border-radius: 24px;
            border: 1px solid #E2E8F0;
            padding: 20px;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.07);
            min-height: 132px;
        }

        .result-card .label {
            font-size: 14px;
            color: #64748B;
            font-weight: 700;
            margin-bottom: 8px;
            line-height: 1.35;
        }

        .result-card .value {
            font-size: 32px;
            font-weight: 850;
            color: #0F172A;
            margin-bottom: 8px;
        }

        .result-card .caption {
            color: #64748B;
            font-size: 13px;
            line-height: 1.35;
        }

        .recommendation {
            border-radius: 22px;
            padding: 20px 22px;
            margin-top: 18px;
            border: 1px solid;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.06);
        }

        .recommendation h3 {
            margin-top: 0;
            margin-bottom: 8px;
        }

        .recommendation p {
            margin-bottom: 0;
            font-size: 15px;
            line-height: 1.6;
        }

        .rec-safe {
            background: #EFF6FF;
            border-color: #BFDBFE;
            color: #1D4ED8;
        }

        .rec-warning {
            background: #FFF7ED;
            border-color: #FED7AA;
            color: #C2410C;
        }

        .rec-danger {
            background: #FEF2F2;
            border-color: #FECACA;
            color: #B91C1C;
        }

        .info-strip {
            background: #F8FAFC;
            border: 1px dashed #CBD5E1;
            border-radius: 18px;
            padding: 14px 16px;
            color: #334155;
            font-size: 14px;
            line-height: 1.55;
        }

        .footer-note {
            color: #64748B;
            font-size: 13px;
            margin-top: 8px;
            line-height: 1.45;
        }

        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 18px;
            padding: 14px 14px;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
        }

        .stButton > button {
            border-radius: 14px;
            height: 48px;
            font-weight: 800;
            background: #2563EB;
            color: white;
            border: 0;
        }

        .stButton > button:hover {
            background: #1D4ED8;
            color: white;
            border: 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD DATA DAN MODEL
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        return None, None

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return pd.DataFrame()

    data = pd.read_excel(DATA_PATH, sheet_name="Dataset_100_Hari")
    data["Tanggal"] = pd.to_datetime(data["Tanggal"])
    return data


@st.cache_data
def load_optional_csv(path_string):
    path = Path(path_string)

    if not path.exists():
        return pd.DataFrame()

    if "prediksi" in path.name:
        return pd.read_csv(path, parse_dates=["Tanggal"])

    return pd.read_csv(path)


model, metadata = load_model()
data = load_dataset()

if data.empty:
    st.error(
        "Dataset tidak ditemukan. Pastikan file Excel berada di folder "
        "`data/data_telur_peternakan_A.xlsx`."
    )
    st.stop()

if model is None:
    st.error(
        "Model belum tersedia. Jalankan `python train_model.py` terlebih dahulu, "
        "lalu buka ulang aplikasi dengan `python -m streamlit run app.py`."
    )
    st.stop()


# ============================================================
# FUNGSI BANTUAN
# ============================================================

def format_number(value):
    try:
        return f"{float(value):,.0f}".replace(",", ".")
    except Exception:
        return str(value)


def render_header(title, subtitle, badge="Sistem Prediksi"):
    st.markdown(
        f"""
        <div class="hero">
            <div class="badge">🥚 {badge}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label, value, caption):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_card(label, value, caption=""):
    st.markdown(
        f"""
        <div class="result-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
            <div class="caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_recommendation(predicted_demand, stock_available, estimated_stock_end, shortage):
    if shortage > 0:
        return {
            "status": "Risiko Kekurangan Stok",
            "class": "rec-danger",
            "icon": "🔴",
            "message": (
                f"Permintaan diprediksi melebihi stok sekitar {format_number(shortage)} butir. "
                "Peternak disarankan menyiapkan tambahan stok, memprioritaskan pelanggan tetap, "
                "atau mengatur ulang distribusi agar pesanan utama tetap terpenuhi."
            ),
        }

    if estimated_stock_end > 250:
        return {
            "status": "Stok Berlebih",
            "class": "rec-warning",
            "icon": "🟡",
            "message": (
                f"Stok diperkirakan masih tersisa {format_number(estimated_stock_end)} butir. "
                "Peternak dapat mempertimbangkan promosi, penawaran ke distributor tambahan, "
                "atau perluasan penjualan agar telur tidak terlalu lama tersimpan."
            ),
        }

    return {
        "status": "Stok Aman",
        "class": "rec-safe",
        "icon": "🔵",
        "message": (
            f"Stok diperkirakan mencukupi. Dari total stok tersedia {format_number(stock_available)} butir, "
            f"permintaan pasar sekitar {format_number(predicted_demand)} butir dan sisa stok sekitar "
            f"{format_number(estimated_stock_end)} butir. Kondisi ini tergolong aman untuk penjualan harian."
        ),
    }


def show_recommendation_box(rec):
    st.markdown(
        f"""
        <div class="recommendation {rec['class']}">
            <h3>{rec['icon']} {rec['status']}</h3>
            <p>{rec['message']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
            <h2>🥚 Sistem Prediksi Permintaan Telur Harian</h2>
            <p>Membantu memperkirakan permintaan pasar dan kesiapan stok telur setiap hari.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    menu = st.radio(
        "Pilih Menu",
        ["Dashboard", "Prediksi", "Data & Evaluasi", "Tentang Sistem"],
        label_visibility="collapsed",
    )

    st.divider()

    with st.expander("Info Teknis Sistem"):
        st.caption("Model yang digunakan")
        st.write("Random Forest Regression")

        st.caption("Jumlah dataset")
        st.write(f"{metadata.get('jumlah_data', len(data))} hari")

        st.caption("Status")
        st.write("Model siap digunakan")


# ============================================================
# HALAMAN DASHBOARD
# ============================================================

if menu == "Dashboard":
    render_header(
        "Dashboard Prediksi Permintaan Telur",
        "Ringkasan data produksi, permintaan, stok, dan pola event sebagai dasar pengambilan keputusan harian.",
        badge="Sistem Informasi Prediksi",
    )

    profile_col, purpose_col = st.columns([1.1, 1.4], gap="large")

    with profile_col:
        st.markdown(
            """
            <div class="soft-card">
                <h3>Profil Peternakan</h3>
                <p><b>Nama objek:</b> Peternakan Petelur Getasan</p>
                <p><b>Jenis usaha:</b> Peternakan ayam petelur</p>
                <p><b>Jumlah ayam petelur:</b> ±65.000 ekor</p>
                <p><b>Produksi harian:</b> sekitar 5.600 butir telur</p>
                <p><b>Fokus sistem:</b> prediksi permintaan pasar dan kesiapan stok telur harian.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with purpose_col:
        st.markdown(
            """
            <div class="soft-card">
                <h3>Tujuan Sistem</h3>
                <p>
                    Sistem ini dibuat untuk membantu pengelola Peternakan Petelur Getasan
                    memperkirakan jumlah telur yang kemungkinan diminta pasar pada hari tertentu.
                </p>
                <p>
                    Hasil prediksi dapat digunakan sebagai pertimbangan dalam menyiapkan stok,
                    mengatur distribusi, dan mengurangi risiko kekurangan atau kelebihan telur.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Ringkasan Data 100 Hari</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        render_metric_card(
            "Jumlah Data",
            f"{len(data)} hari",
            "Data historis untuk melatih model",
        )

    with c2:
        render_metric_card(
            "Rata-rata Produksi",
            f"{format_number(data['Produksi_Telur'].mean())} butir",
            "Produksi harian relatif stabil",
        )

    with c3:
        render_metric_card(
            "Rata-rata Permintaan",
            f"{format_number(data['Permintaan_Aktual'].mean())} butir",
            "Rata-rata kebutuhan pasar",
        )

    with c4:
        render_metric_card(
            "Hari Stok Habis",
            f"{int((data['Stok_Akhir'] == 0).sum())} hari",
            "Menunjukkan risiko stok tidak cukup",
        )

    st.markdown('<div class="section-title">Pola Permintaan dan Penjualan</div>', unsafe_allow_html=True)

    chart_col, event_col = st.columns([1.55, 1], gap="large")

    with chart_col:
        st.subheader("Tren Harian")
        trend = data.set_index("Tanggal")[["Permintaan_Aktual", "Jumlah_Terjual"]]
        trend.columns = ["Permintaan Aktual", "Jumlah Terjual"]
        st.line_chart(trend, use_container_width=True)
        st.markdown(
            '<div class="footer-note">Grafik ini membantu melihat naik turunnya permintaan dan penjualan telur dari hari ke hari.</div>',
            unsafe_allow_html=True,
        )

    with event_col:
        st.subheader("Permintaan per Event")

        event_summary = (
            data.groupby("Jenis_Event", as_index=False)["Permintaan_Aktual"]
            .mean()
            .sort_values("Permintaan_Aktual", ascending=False)
        )

        event_summary["Permintaan_Aktual"] = event_summary["Permintaan_Aktual"].round(0).astype(int)
        event_summary = event_summary.rename(
            columns={
                "Jenis_Event": "Event",
                "Permintaan_Aktual": "Rata-rata",
            }
        )

        st.dataframe(event_summary, use_container_width=True, hide_index=True)

        st.markdown(
            '<div class="footer-note">Event tertentu seperti Lebaran, pasar murah, atau hajatan dapat memengaruhi permintaan.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Data Terbaru</div>', unsafe_allow_html=True)

    st.dataframe(
        data.tail(10)[[
            "Tanggal",
            "Hari",
            "Produksi_Telur",
            "Stok_Awal",
            "Harga_per_kg",
            "Jenis_Event",
            "Permintaan_Aktual",
            "Jumlah_Terjual",
            "Stok_Akhir",
        ]],
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# HALAMAN PREDIKSI
# ============================================================

elif menu == "Prediksi":
    render_header(
        "Perhitungan Prediksi Permintaan",
        "Masukkan kondisi hari yang akan dianalisis untuk mengetahui perkiraan permintaan pasar, kesiapan stok, dan rekomendasi keputusan.",
        badge="Analisis Harian",
    )

    st.markdown(
        """
        <div class="info-strip">
            <b>Catatan:</b> input pada halaman ini digunakan untuk memprediksi kondisi hari baru.
            Data Excel digunakan sebagai data masa lalu untuk melatih model.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    with st.form("prediction_form"):
        left, right = st.columns(2, gap="large")

        with left:
            tanggal = st.date_input("Tanggal prediksi")

            produksi = st.number_input(
                "Produksi telur hari ini (butir)",
                min_value=5000,
                max_value=6500,
                value=5600,
                step=10,
                help="Pada data simulasi, produksi Peternakan Petelur Getasan dibuat stabil sekitar 5.600 butir per hari.",
            )

            stok_awal = st.number_input(
                "Stok awal / sisa kemarin (butir)",
                min_value=0,
                max_value=3000,
                value=50,
                step=10,
            )

        with right:
            harga = st.number_input(
                "Harga telur per kg (Rp)",
                min_value=20000,
                max_value=40000,
                value=28200,
                step=100,
            )

            ada_event = st.selectbox(
                "Apakah ada event?",
                ["Tidak", "Ya"],
                help="Pilih Ya jika ada hari besar, pasar murah, hajatan, promo distributor, atau event lainnya.",
            )

            jenis_event = st.selectbox(
                "Jenis event",
                EVENT_OPTIONS,
                help="Jika tidak ada event, pilih 'Tidak Ada'. Jika memilih Ada event = Tidak, sistem tetap otomatis memakai 'Tidak Ada'.",
            )

        submitted = st.form_submit_button(
            "Hitung Prediksi Permintaan",
            use_container_width=True,
        )

    if submitted:
        if ada_event == "Tidak":
            jenis_event = "Tidak Ada"

        if ada_event == "Ya" and jenis_event == "Tidak Ada":
            st.warning(
                "Kamu memilih 'Ada event = Ya', tetapi jenis event masih 'Tidak Ada'. "
                "Silakan pilih jenis event yang sesuai agar hasil prediksi lebih tepat."
            )
            st.stop()

        tanggal_pd = pd.Timestamp(tanggal)
        hari = HARI_MAP[tanggal_pd.dayofweek]
        bulan = int(tanggal_pd.month)
        akhir_pekan = int(tanggal_pd.dayofweek >= 5)

        input_df = pd.DataFrame([{
            "Produksi_Telur": int(produksi),
            "Stok_Awal": int(stok_awal),
            "Harga_per_kg": int(harga),
            "Bulan": bulan,
            "Akhir_Pekan": akhir_pekan,
            "Hari": hari,
            "Ada_Event": ada_event,
            "Jenis_Event": jenis_event,
        }])

        predicted_demand = int(np.rint(model.predict(input_df)[0]))
        predicted_demand = max(0, predicted_demand)

        stock_available = int(produksi + stok_awal)
        estimated_sold = int(min(predicted_demand, stock_available))
        estimated_stock_end = int(max(0, stock_available - predicted_demand))
        shortage = int(max(0, predicted_demand - stock_available))

        st.markdown('<div class="section-title">Hasil Prediksi</div>', unsafe_allow_html=True)

        r1, r2, r3, r4 = st.columns(4)

        with r1:
            render_result_card(
                "Perkiraan Permintaan Pasar",
                f"{format_number(predicted_demand)} butir",
                "Hasil utama dari model",
            )

        with r2:
            render_result_card(
                "Total Telur Siap Jual",
                f"{format_number(stock_available)} butir",
                "Produksi hari ini + stok awal",
            )

        with r3:
            render_result_card(
                "Perkiraan Telur Terjual",
                f"{format_number(estimated_sold)} butir",
                "Jumlah yang kemungkinan dapat dilayani",
            )

        with r4:
            render_result_card(
                "Perkiraan Sisa Telur",
                f"{format_number(estimated_stock_end)} butir",
                "Sisa setelah memenuhi permintaan",
            )

        recommendation = build_recommendation(
            predicted_demand=predicted_demand,
            stock_available=stock_available,
            estimated_stock_end=estimated_stock_end,
            shortage=shortage,
        )

        show_recommendation_box(recommendation)

        st.markdown('<div class="section-title">Perbandingan Permintaan dan Stok</div>', unsafe_allow_html=True)

        comparison_df = pd.DataFrame({
            "Kategori": [
                "Perkiraan Permintaan",
                "Total Telur Siap Jual",
                "Perkiraan Terjual",
                "Perkiraan Sisa",
            ],
            "Jumlah Butir": [
                predicted_demand,
                stock_available,
                estimated_sold,
                estimated_stock_end,
            ],
        }).set_index("Kategori")

        st.bar_chart(comparison_df, use_container_width=True)

        st.markdown('<div class="section-title">Ringkasan Input</div>', unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="soft-card">
                <p><b>Tanggal:</b> {tanggal_pd.strftime('%d-%m-%Y')} ({hari})</p>
                <p><b>Event:</b> {jenis_event}</p>
                <p><b>Produksi:</b> {format_number(produksi)} butir</p>
                <p><b>Stok awal:</b> {format_number(stok_awal)} butir</p>
                <p><b>Harga:</b> Rp{format_number(harga)} per kg</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            "Hasil prediksi digunakan sebagai alat bantu keputusan. Keputusan akhir tetap dilakukan oleh pengelola peternakan."
        )


# ============================================================
# HALAMAN DATA & EVALUASI
# ============================================================

elif menu == "Data & Evaluasi":
    render_header(
        "Data dan Evaluasi Model",
        "Halaman ini menampilkan dataset, hasil pengujian model, dan faktor yang paling berpengaruh pada prediksi.",
        badge="Evaluasi Model",
    )

    metrics = metadata.get("metrics", {})

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        render_metric_card(
            "MAE",
            f"{metrics.get('mae', 0):.2f}",
            "Rata-rata selisih prediksi dalam butir",
        )

    with m2:
        render_metric_card(
            "RMSE",
            f"{metrics.get('rmse', 0):.2f}",
            "Kesalahan dengan penalti lebih besar",
        )

    with m3:
        render_metric_card(
            "R-Squared",
            f"{metrics.get('r2', 0):.3f}",
            "Kemampuan model membaca pola data",
        )

    with m4:
        render_metric_card(
            "MAPE",
            f"{metrics.get('mape_percent', 0):.2f}%",
            "Persentase rata-rata kesalahan",
        )

    st.markdown(
        """
        <div class="info-strip">
            Karena target yang diprediksi berupa angka, evaluasi yang digunakan adalah MAE, RMSE,
            R-Squared, MAPE, dan cross-validation. Accuracy, precision, recall, F1-score,
            dan confusion matrix lebih tepat untuk klasifikasi, bukan regresi.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    tabs = st.tabs(["Dataset", "Prediksi Data Uji", "Pentingnya Fitur"])

    with tabs[0]:
        st.subheader("Dataset 100 Hari")
        st.dataframe(data, use_container_width=True, hide_index=True)

        with open(DATA_PATH, "rb") as file:
            st.download_button(
                "Unduh Dataset Excel",
                file,
                file_name="data_telur_peternakan_A.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

    with tabs[1]:
        st.subheader("Perbandingan Aktual dan Prediksi")
        prediction_result = load_optional_csv(str(PREDICTION_RESULT_PATH))

        if prediction_result.empty:
            st.warning("File hasil pengujian belum tersedia. Jalankan `python train_model.py`.")
        else:
            chart_df = prediction_result.set_index("Tanggal")[
                ["Permintaan_Aktual", "Prediksi_Permintaan"]
            ]

            chart_df.columns = ["Aktual", "Prediksi"]
            st.line_chart(chart_df, use_container_width=True)
            st.dataframe(prediction_result, use_container_width=True, hide_index=True)

    with tabs[2]:
        st.subheader("Faktor yang Berpengaruh")
        importance = load_optional_csv(str(IMPORTANCE_PATH))

        if importance.empty:
            st.warning("Feature importance belum tersedia. Jalankan `python train_model.py`.")
        else:
            top_importance = importance.head(12).set_index("Fitur")
            st.bar_chart(top_importance["Importance"], use_container_width=True)
            st.dataframe(importance, use_container_width=True, hide_index=True)


# ============================================================
# HALAMAN TENTANG SISTEM
# ============================================================

elif menu == "Tentang Sistem":
    render_header(
        "Tentang Sistem",
        "Penjelasan singkat mengenai tujuan, data, metode, alur kerja, dan batasan sistem prediksi permintaan telur.",
        badge="Informasi Sistem",
    )

    st.markdown('<div class="section-title">Masalah yang Diangkat</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="soft-card">
            <p>
                Peternakan Petelur Getasan memiliki produksi telur harian yang relatif stabil,
                yaitu sekitar 5.600 butir per hari. Namun, permintaan pasar tidak selalu sama.
                Permintaan dapat meningkat ketika ada event seperti Ramadan, Lebaran,
                Tahun Baru, pasar murah, hajatan besar, atau promo distributor.
            </p>
            <p>
                Jika pengelola peternakan tidak memperkirakan permintaan dengan baik, maka
                dapat terjadi kekurangan stok atau kelebihan stok. Oleh karena itu, sistem ini
                dibuat sebagai alat bantu untuk memperkirakan permintaan telur harian.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Jenis Machine Learning</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="soft-card">
            <p>
                Project ini menggunakan <b>regresi</b> karena output yang diprediksi berupa angka,
                yaitu jumlah permintaan telur harian. Model yang digunakan adalah
                <b>Random Forest Regressor</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Alur Sistem</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div class="soft-card">
            <ol>
                <li>Mengumpulkan dataset harian 100 hari.</li>
                <li>Membersihkan data dan mengecek nilai kosong.</li>
                <li>Mengubah kategori hari dan event menggunakan one-hot encoding.</li>
                <li>Membagi data menjadi data training dan testing.</li>
                <li>Melatih model Random Forest Regression.</li>
                <li>Mengevaluasi model menggunakan MAE, RMSE, R-Squared, MAPE, dan cross-validation.</li>
                <li>Menghubungkan model dengan aplikasi web Streamlit.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Batasan Project</div>', unsafe_allow_html=True)

    st.warning(
        "Dataset yang digunakan merupakan data simulasi 100 hari berdasarkan kondisi Peternakan Petelur Getasan. "
        "Untuk penggunaan nyata, sistem perlu dilatih ulang menggunakan data lapangan asli yang lebih panjang."
    )

    st.markdown('<div class="section-title">Info Teknis</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="soft-card">
            <p><b>Model:</b> Random Forest Regression</p>
            <p><b>Jumlah data:</b> {metadata.get('jumlah_data', len(data))} hari</p>
            <p><b>Target prediksi:</b> Permintaan_Aktual</p>
            <p><b>Status:</b> Model siap digunakan setelah proses training.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )