import glob
import io
import os
from pathlib import Path

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Dashboard Klasifikasi Logat & Gender Nusantara (SVM)",
    layout="wide",
)

# Path relatif terhadap lokasi dashboard_svm.py (jalan di Windows & Streamlit Cloud)
BASE_DIR = Path(__file__).resolve().parent


def resolve_asset(*names: str) -> str:
    search_dirs = [BASE_DIR, BASE_DIR / "id2", BASE_DIR / "models", BASE_DIR / "assets"]
    for folder in search_dirs:
        if not folder.exists():
            continue
        for name in names:
            direct = folder / name
            if direct.is_file():
                return str(direct)
        # Fallback case-insensitive (Linux peka huruf besar-kecil, mis. .jpeg vs .JPEG)
        wanted = {n.lower() for n in names}
        for item in folder.iterdir():
            if item.is_file() and item.name.lower() in wanted:
                return str(item)
    return str(BASE_DIR / names[0])


DATASET_PATH = str(BASE_DIR / "id2")
MODEL_LOGAT_PATH = resolve_asset("model_svm_logat.pkl")
MODEL_GENDER_PATH = resolve_asset("model_svm_gender.pkl")
HEADER_IMAGE_PATH = resolve_asset("header_dashboard.JPEG", "header_dashboard.jpeg", "header_dashboard.jpg")

MAPPING_LOGAT = {
    "J": "Logat J (Jawa)",
    "L": "Logat L (Jawa Timuran)",
    "M": "Logat M (Madura)",
    "S": "Logat S (Sunda)",
    "T": "Logat T (Tengahan)",
}

MAPPING_GENDER = {
    "M": "Male (Laki-laki)",
    "F": "Female (Perempuan)",
}

# Tema terang berkontras tinggi (kertas hangat, biru dongker, emas)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #faf8f5;
        color: #1e293b;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .header-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        border: 1px solid #1e3a8a;
        border-left: 5px solid #d97706;
        border-radius: 10px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .header-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 6px 0;
        letter-spacing: -0.01em;
    }
    .header-subtitle {
        font-size: 0.92rem;
        color: #e2e8f0;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-top: 3px solid #1e3a8a;
        border-radius: 10px;
        padding: 14px 16px;
    }
    div[data-testid="stMetric"] label {
        color: #475569 !important;
        font-weight: 600;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 700;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        overflow: hidden;
    }
    .stTabs [data-baseweb="tab"] {
        color: #334155;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #1e3a8a !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def set_light_matplotlib_style():
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#1e293b",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
        }
    )


set_light_matplotlib_style()


@st.cache_resource
def load_svm_model(model_path: str):
    if os.path.isfile(model_path):
        return joblib.load(model_path)
    return None


@st.cache_data
def build_audio_index(base_dir: str) -> dict:
    index_map = {}
    if os.path.isdir(base_dir):
        for p in glob.glob(os.path.join(base_dir, "**", "*.wav"), recursive=True):
            audio_id = os.path.splitext(os.path.basename(p))[0]
            index_map[audio_id] = p
    return index_map


def load_audio_bytes(source, sr: int = 16000):
    raw = source.getvalue() if hasattr(source, "getvalue") else source.read()
    return librosa.load(io.BytesIO(raw), sr=sr)


def ekstrak_fitur_dari_audio(y: np.ndarray, sr: int = 16000, n_mfcc: int = 40) -> np.ndarray:
    y_trimmed, _ = librosa.effects.trim(y)
    if len(y_trimmed) == 0:
        y_trimmed = y
    mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    return np.hstack([mfcc_mean, mfcc_std])


def render_prediction_output(fitur: np.ndarray, svm_logat, svm_gender, true_code: str = None):
    pred_logat_code = svm_logat.predict([fitur])[0]
    pred_logat_label = MAPPING_LOGAT.get(pred_logat_code, f"Kode {pred_logat_code}")

    if svm_gender is not None:
        pred_gender_code = svm_gender.predict([fitur])[0]
        pred_gender_label = MAPPING_GENDER.get(pred_gender_code, f"Kode {pred_gender_code}")
    else:
        pred_gender_label = "Model gender belum dimuat"

    st.success("Proses ekstraksi fitur MFCC dan inferensi SVM selesai.")

    if true_code is not None:
        col1, col2, col3 = st.columns(3)
        col1.metric("Prediksi Logat (SVM)", pred_logat_label)
        col2.metric("Prediksi Gender (SVM)", pred_gender_label)
        col3.metric("Label Referensi ID", MAPPING_LOGAT.get(true_code, true_code))
    else:
        col1, col2 = st.columns(2)
        col1.metric("Prediksi Logat (SVM)", pred_logat_label)
        col2.metric("Prediksi Gender (SVM)", pred_gender_label)

    prob_cols = st.columns(2)
    with prob_cols[0]:
        if hasattr(svm_logat, "predict_proba"):
            st.caption("Probabilitas Kelas Logat")
            probs_logat = svm_logat.predict_proba([fitur])[0]
            df_prob_logat = pd.DataFrame(
                {
                    "Kelas Logat": [MAPPING_LOGAT.get(c, c) for c in svm_logat.classes_],
                    "Probabilitas": np.round(probs_logat, 4),
                }
            ).sort_values("Probabilitas", ascending=False)
            st.dataframe(df_prob_logat, use_container_width=True, hide_index=True)

    with prob_cols[1]:
        if svm_gender is not None and hasattr(svm_gender, "predict_proba"):
            st.caption("Probabilitas Kelas Gender")
            probs_gender = svm_gender.predict_proba([fitur])[0]
            df_prob_gender = pd.DataFrame(
                {
                    "Kelas Gender": [MAPPING_GENDER.get(c, c) for c in svm_gender.classes_],
                    "Probabilitas": np.round(probs_gender, 4),
                }
            ).sort_values("Probabilitas", ascending=False)
            st.dataframe(df_prob_gender, use_container_width=True, hide_index=True)


svm_logat = load_svm_model(MODEL_LOGAT_PATH)
svm_gender = load_svm_model(MODEL_GENDER_PATH)
audio_index = build_audio_index(DATASET_PATH)

if os.path.isfile(HEADER_IMAGE_PATH):
    st.image(HEADER_IMAGE_PATH, use_container_width=True)

st.markdown(
    """
    <div class="header-card">
        <div class="header-title">Sistem Klasifikasi Logat dan Gender Nusantara Berbasis SVM</div>
        <p class="header-subtitle">
            Representasi Akustik 80 Fitur MFCC (40 Mean + 40 Std Dev) pada Tuturan Bahasa Indonesia |
            Ayuning Maretania Qurbani (NRP: 6003252001) — Magister Statistika ITS
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if svm_logat is None:
    found_files = sorted(p.name for p in BASE_DIR.iterdir())
    st.error(
        f"File `model_svm_logat.pkl` tidak ditemukan. "
        f"Isi folder `{BASE_DIR.name}` saat ini: `{found_files}`"
    )
    st.stop()

if svm_gender is None:
    st.warning(
        "File `model_svm_gender.pkl` belum ditemukan di repo. "
        "Prediksi logat tetap aktif."
    )

st.sidebar.title("Navigasi")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "1. Ringkasan & Sebaran Data",
        "2. Evaluasi Model SVM",
        "3. Prediksi Audio Interaktif",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption(f"Total Audio Terindeks: {len(audio_index):,} file")
st.sidebar.caption("Model Utama: SVM (Kernel RBF)")

if menu == "1. Ringkasan & Sebaran Data":
    st.subheader("Ringkasan Dataset dan Distribusi Kelas Logat")

    k1, k2, k3 = st.columns(3)
    k1.metric("Jumlah Data Latih", "8,184 sampel")
    k2.metric("Jumlah Data Uji", "2,046 sampel")
    k3.metric("Dimensi Fitur MFCC", "80 fitur")

    st.markdown("---")
    col_left, col_right = st.columns([1.1, 1.3])

    df_dist = pd.DataFrame(
        {
            "Kode": ["L", "S", "M", "J", "T"],
            "Kategori Logat": [
                "Logat L (Jawa Timuran)",
                "Logat S (Sunda)",
                "Logat M (Madura)",
                "Logat J (Jawa)",
                "Logat T (Tengahan)",
            ],
            "Jumlah Train": [2372, 2123, 1323, 1313, 1053],
            "Jumlah Test": [598, 517, 327, 337, 267],
        }
    )

    with col_left:
        st.dataframe(df_dist, use_container_width=True, hide_index=True)

    with col_right:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        sns.barplot(data=df_dist, x="Kode", y="Jumlah Train", color="#1e3a8a", ax=ax)
        ax.set_title("Distribusi Sampel Data Latih per Kelas Logat", fontsize=11, fontweight="bold")
        ax.set_xlabel("Kode Logat")
        ax.set_ylabel("Jumlah Sampel")
        ax.grid(axis="y")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

elif menu == "2. Evaluasi Model SVM":
    st.subheader("Evaluasi Performa Model Support Vector Machine (Kernel RBF)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Akurasi Test (Logat)", "99.56%")
    m2.metric("Akurasi Train (Logat)", "100.00%")
    m3.metric("Macro F1-Score", "0.9950")
    m4.metric("Kernel & C", "RBF | C = 5.0")

    st.markdown("---")
    col_rep, col_cmp = st.columns([1.2, 1])

    with col_rep:
        st.markdown("**Classification Report Kelas Logat (Data Test, n = 2,046)**")
        report_df = pd.DataFrame(
            {
                "Kelas Logat": [
                    "Logat J (Jawa)",
                    "Logat L (Jawa Timuran)",
                    "Logat M (Madura)",
                    "Logat S (Sunda)",
                    "Logat T (Tengahan)",
                ],
                "Precision": [1.00, 0.99, 1.00, 1.00, 0.99],
                "Recall": [0.99, 1.00, 1.00, 0.99, 1.00],
                "F1-Score": [0.99, 0.99, 1.00, 1.00, 1.00],
                "Support": [337, 598, 327, 517, 267],
            }
        )
        st.dataframe(report_df, use_container_width=True, hide_index=True)

    with col_cmp:
        st.markdown("**Perbandingan Akurasi Uji Antar Model**")
        comp_df = pd.DataFrame(
            {
                "Model": ["SVM (RBF)", "MLP Neural Net", "Random Forest", "KNN"],
                "Akurasi (%)": [99.56, 99.32, 98.48, 97.61],
            }
        )
        fig, ax = plt.subplots(figsize=(6, 3.6))
        sns.barplot(data=comp_df, x="Akurasi (%)", y="Model", color="#b45309", ax=ax)
        ax.set_xlim(95, 100)
        ax.set_title("Akurasi Data Test per Algoritma", fontsize=11, fontweight="bold")
        ax.grid(axis="x")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

elif menu == "3. Prediksi Audio Interaktif":
    st.subheader("Prediksi Logat dan Gender Audio Menggunakan SVM")
    st.caption("Inferensi menggunakan pipeline tersimpan (`StandardScaler` + `SVC`) tanpa data leakage.")

    tab_id, tab_upload, tab_record = st.tabs(
        ["Berdasarkan Audio ID", "Unggah File Audio (.wav)", "Rekam Suara Langsung"]
    )

    with tab_id:
        if not audio_index:
            st.info(
                "Tidak ada sampel `.wav` di folder `id2/` repo. "
                "Gunakan tab **Unggah File Audio (.wav)** atau **Rekam Suara Langsung**."
            )
        default_id = "ID2LM010R-0001" if "ID2LM010R-0001" in audio_index else (next(iter(audio_index), ""))
        audio_id_input = st.text_input("Masukkan Audio ID:", value=default_id).strip()

        if st.button("Jalankan Prediksi", key="btn_pred_id", type="primary"):
            if not audio_id_input:
                st.warning("Silakan masukkan Audio ID terlebih dahulu.")
            elif audio_id_input not in audio_index:
                st.error(f"Audio ID `{audio_id_input}` tidak ditemukan di folder `id2/`.")
            else:
                file_path = audio_index[audio_id_input]
                st.audio(file_path)
                with st.spinner("Memuat rekaman, mengekstrak MFCC, dan memprediksi..."):
                    y, sr = librosa.load(file_path, sr=16000)
                    fitur = ekstrak_fitur_dari_audio(y, sr=sr)
                    true_code = audio_id_input[3].upper() if len(audio_id_input) > 3 else None
                    render_prediction_output(fitur, svm_logat, svm_gender, true_code=true_code)

    with tab_upload:
        uploaded_file = st.file_uploader("Pilih file rekaman audio (.wav):", type=["wav"])
        if uploaded_file is not None:
            st.audio(uploaded_file)
            if st.button("Jalankan Prediksi File", key="btn_pred_upload", type="primary"):
                with st.spinner("Mengekstrak MFCC dan memprediksi dengan SVM..."):
                    try:
                        y, sr = load_audio_bytes(uploaded_file, sr=16000)
                        if len(y) == 0:
                            st.error("Isi audio kosong.")
                        else:
                            fitur = ekstrak_fitur_dari_audio(y, sr=sr)
                            render_prediction_output(fitur, svm_logat, svm_gender, true_code=None)
                    except Exception as exc:
                        st.error(f"Gagal membaca file audio: {exc}")

    with tab_record:
        st.info("Klik ikon mikrofon di bawah untuk mulai merekam tuturan bahasa Indonesia (disarankan durasi 2–5 detik), lalu klik berhenti.")
        recorded_audio = st.audio_input("Rekam suara langsung:")

        if recorded_audio is not None:
            st.audio(recorded_audio)
            if st.button("Jalankan Prediksi Rekaman", key="btn_pred_record", type="primary"):
                with st.spinner("Memproses rekaman mikrofon, mengekstrak MFCC, dan memprediksi..."):
                    try:
                        y, sr = load_audio_bytes(recorded_audio, sr=16000)
                        if len(y) == 0:
                            st.error("Audio rekaman kosong. Silakan ulangi perekaman.")
                        else:
                            fitur = ekstrak_fitur_dari_audio(y, sr=sr)
                            render_prediction_output(fitur, svm_logat, svm_gender, true_code=None)
                    except Exception as exc:
                        st.error(f"Gagal memproses rekaman: {exc}")
