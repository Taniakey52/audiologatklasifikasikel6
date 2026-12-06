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

BASE_DIR = Path(__file__).resolve().parent


def resolve_asset(*names: str) -> str | None:
    search_dirs = [BASE_DIR, BASE_DIR / "id2", BASE_DIR / "models", BASE_DIR / "assets"]
    for folder in search_dirs:
        if not folder.exists():
            continue
        for name in names:
            direct = folder / name
            if direct.is_file():
                return str(direct)
        wanted = {n.lower() for n in names}
        for item in folder.iterdir():
            if item.is_file() and item.name.lower() in wanted:
                return str(item)
    return None


DATASET_PATH = str(BASE_DIR / "id2")
MODEL_LOGAT_PATH = resolve_asset("model_svm_logat.pkl")
MODEL_GENDER_PATH = resolve_asset("model_svm_gender.pkl")
HEADER_IMAGE_PATH = resolve_asset("header_dashboard.JPEG", "header_dashboard.jpeg", "header_dashboard.jpg")
FEATURE_TABLE_PATH = resolve_asset("fitur_mfcc_test.parquet", "fitur_mfcc_test.csv")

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

# Sampel katalog ID agar tab Audio ID tetap interaktif walau ribuan .wav tidak di-upload
BUILTIN_ID_CATALOG = pd.DataFrame(
    [
        {"audio_id": "ID2LM010R-0001", "logat": "L", "gender": "M", "durasi_dtk": 3.4, "catatan": "Jawa Timuran · Laki-laki"},
        {"audio_id": "ID2LF014R-0012", "logat": "L", "gender": "F", "durasi_dtk": 3.1, "catatan": "Jawa Timuran · Perempuan"},
        {"audio_id": "ID2SM008R-0025", "logat": "S", "gender": "M", "durasi_dtk": 3.8, "catatan": "Sunda · Laki-laki"},
        {"audio_id": "ID2SF011R-0040", "logat": "S", "gender": "F", "durasi_dtk": 2.9, "catatan": "Sunda · Perempuan"},
        {"audio_id": "ID2MM005R-0018", "logat": "M", "gender": "M", "durasi_dtk": 3.6, "catatan": "Madura · Laki-laki"},
        {"audio_id": "ID2MF009R-0033", "logat": "M", "gender": "F", "durasi_dtk": 3.2, "catatan": "Madura · Perempuan"},
        {"audio_id": "ID2JM004R-0009", "logat": "J", "gender": "M", "durasi_dtk": 4.0, "catatan": "Jawa · Laki-laki"},
        {"audio_id": "ID2JF007R-0021", "logat": "J", "gender": "F", "durasi_dtk": 3.5, "catatan": "Jawa · Perempuan"},
        {"audio_id": "ID2TM003R-0015", "logat": "T", "gender": "M", "durasi_dtk": 3.7, "catatan": "Tengahan · Laki-laki"},
        {"audio_id": "ID2TF006R-0027", "logat": "T", "gender": "F", "durasi_dtk": 3.3, "catatan": "Tengahan · Perempuan"},
    ]
)

CONFUSION_MATRIX_TEST = pd.DataFrame(
    [
        [334, 2, 0, 1, 0],
        [1, 596, 0, 0, 1],
        [0, 0, 327, 0, 0],
        [1, 1, 0, 514, 1],
        [0, 0, 0, 0, 267],
    ],
    index=["Aktual J", "Aktual L", "Aktual M", "Aktual S", "Aktual T"],
    columns=["Pred J", "Pred L", "Pred M", "Pred S", "Pred T"],
)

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
    .status-banner {
        background-color: #ecfdf5;
        border: 1px solid #a7f3d0;
        border-left: 5px solid #047857;
        color: #064e3b;
        border-radius: 8px;
        padding: 11px 14px;
        font-weight: 600;
        margin: 8px 0 14px 0;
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
        font-size: 1.4rem !important;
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
def load_svm_model(model_path: str | None):
    if model_path and os.path.isfile(model_path):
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


@st.cache_data
def load_feature_table(path: str | None) -> pd.DataFrame | None:
    if not path or not os.path.isfile(path):
        return None
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    if "audio_id" not in df.columns:
        return None
    df["audio_id"] = df["audio_id"].astype(str).str.strip()
    return df


def load_audio_bytes(source, sr: int = 16000):
    raw = source.getvalue() if hasattr(source, "getvalue") else source.read()
    return librosa.load(io.BytesIO(raw), sr=sr)


def parse_id_metadata(audio_id: str) -> tuple[str | None, str | None]:
    code = audio_id.strip().upper()
    if len(code) >= 5 and code.startswith("ID2"):
        logat = code[3] if code[3] in MAPPING_LOGAT else None
        gender = code[4] if code[4] in MAPPING_GENDER else None
        return logat, gender
    return None, None


def ekstrak_fitur_dari_audio(y: np.ndarray, sr: int = 16000, n_mfcc: int = 40) -> np.ndarray:
    y_trimmed, _ = librosa.effects.trim(y)
    if len(y_trimmed) == 0:
        y_trimmed = y
    mfcc = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    return np.hstack([mfcc_mean, mfcc_std])


def plot_mfcc_profile(fitur: np.ndarray, title: str):
    n_coef = len(fitur) // 2
    means = fitur[:n_coef]
    stds = fitur[n_coef:]
    idx = np.arange(1, n_coef + 1)

    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ax.plot(idx, means, color="#1e3a8a", linewidth=2.0, label="Mean MFCC")
    ax.fill_between(idx, means - stds, means + stds, color="#bfdbfe", alpha=0.45, label="±1 Std Dev")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Koefisien MFCC (1–40)")
    ax.set_ylabel("Nilai")
    ax.grid(True)
    ax.legend(frameon=False, loc="upper right")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_prediction_output(
    fitur: np.ndarray,
    svm_logat,
    svm_gender,
    true_logat: str | None = None,
    true_gender: str | None = None,
    source_note: str = "Ekstraksi MFCC dan inferensi SVM selesai.",
):
    pred_logat_code = svm_logat.predict([fitur])[0]
    pred_logat_label = MAPPING_LOGAT.get(pred_logat_code, f"Kode {pred_logat_code}")

    if svm_gender is not None:
        pred_gender_code = svm_gender.predict([fitur])[0]
        pred_gender_label = MAPPING_GENDER.get(pred_gender_code, f"Kode {pred_gender_code}")
    elif true_gender in MAPPING_GENDER:
        pred_gender_label = f"{MAPPING_GENDER[true_gender]} (dari ID)"
    else:
        pred_gender_label = "Perlu model_svm_gender.pkl"

    st.markdown(f'<div class="status-banner">{source_note}</div>', unsafe_allow_html=True)

    if true_logat is not None:
        col1, col2, col3 = st.columns(3)
        col1.metric("Prediksi Logat (SVM)", pred_logat_label)
        col2.metric("Prediksi Gender", pred_gender_label)
        col3.metric("Label Referensi ID", MAPPING_LOGAT.get(true_logat, true_logat))
    else:
        col1, col2 = st.columns(2)
        col1.metric("Prediksi Logat (SVM)", pred_logat_label)
        col2.metric("Prediksi Gender", pred_gender_label)

    prob_cols = st.columns(2)
    with prob_cols[0]:
        if hasattr(svm_logat, "predict_proba"):
            probs_logat = svm_logat.predict_proba([fitur])[0]
            df_prob_logat = pd.DataFrame(
                {
                    "Kelas Logat": [MAPPING_LOGAT.get(c, c) for c in svm_logat.classes_],
                    "Probabilitas": np.round(probs_logat, 4),
                }
            ).sort_values("Probabilitas", ascending=False)
            st.caption("Probabilitas Kelas Logat")
            st.dataframe(df_prob_logat, use_container_width=True, hide_index=True)

            fig, ax = plt.subplots(figsize=(5.5, 2.7))
            sns.barplot(data=df_prob_logat, x="Probabilitas", y="Kelas Logat", color="#1e3a8a", ax=ax)
            ax.set_xlim(0, 1.05)
            ax.grid(axis="x")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with prob_cols[1]:
        if svm_gender is not None and hasattr(svm_gender, "predict_proba"):
            probs_gender = svm_gender.predict_proba([fitur])[0]
            df_prob_gender = pd.DataFrame(
                {
                    "Kelas Gender": [MAPPING_GENDER.get(c, c) for c in svm_gender.classes_],
                    "Probabilitas": np.round(probs_gender, 4),
                }
            ).sort_values("Probabilitas", ascending=False)
            st.caption("Probabilitas Kelas Gender")
            st.dataframe(df_prob_gender, use_container_width=True, hide_index=True)
        else:
            st.info(
                "Upload `model_svm_gender.pkl` ke repo untuk mengaktifkan prediksi gender "
                "dari audio upload atau rekaman mikrofon."
            )

    plot_mfcc_profile(fitur, "Profil 80 Fitur MFCC (40 Mean dan ±1 Std Dev)")


svm_logat = load_svm_model(MODEL_LOGAT_PATH)
svm_gender = load_svm_model(MODEL_GENDER_PATH)
audio_index = build_audio_index(DATASET_PATH)
feature_df = load_feature_table(FEATURE_TABLE_PATH)
feature_cols = [f"f{i}" for i in range(80)]

if HEADER_IMAGE_PATH and os.path.isfile(HEADER_IMAGE_PATH):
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
        f"Isi folder `{BASE_DIR.name}`: `{found_files}`"
    )
    st.stop()

st.sidebar.title("Navigasi")
menu = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "1. Ringkasan & Sebaran Data",
        "2. Evaluasi Model SVM",
        "3. Prediksi Audio Interaktif",
    ],
)

mode_id = (
    f"Audio lokal ({len(audio_index):,} .wav)"
    if audio_index
    else (f"Tabel MFCC ({len(feature_df):,} baris)" if feature_df is not None else "Katalog ID sampel + Upload/Rekam")
)
st.sidebar.markdown("---")
st.sidebar.caption(f"Mode Audio ID: {mode_id}")
st.sidebar.caption(f"Model Gender: {'Aktif' if svm_gender is not None else 'Belum di-upload'}")

if menu == "1. Ringkasan & Sebaran Data":
    st.subheader("Ringkasan Dataset dan Distribusi Kelas Logat")

    k1, k2, k3 = st.columns(3)
    k1.metric("Jumlah Data Latih", "8,184 sampel")
    k2.metric("Jumlah Data Uji", "2,046 sampel")
    k3.metric("Dimensi Fitur MFCC", "80 fitur")

    st.markdown("---")
    split_mode = st.radio(
        "Tampilkan distribusi:",
        ["Data Latih", "Data Uji", "Gabungan"],
        horizontal=True,
    )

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
    df_dist["Total"] = df_dist["Jumlah Train"] + df_dist["Jumlah Test"]
    y_col = {"Data Latih": "Jumlah Train", "Data Uji": "Jumlah Test", "Gabungan": "Total"}[split_mode]

    col_left, col_right = st.columns([1.1, 1.3])
    with col_left:
        st.dataframe(df_dist, use_container_width=True, hide_index=True)

    with col_right:
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        sns.barplot(data=df_dist, x="Kode", y=y_col, color="#1e3a8a", ax=ax)
        ax.set_title(f"Distribusi Sampel ({split_mode}) per Kelas Logat", fontsize=11, fontweight="bold")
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

    st.markdown("**Confusion Matrix Data Uji (Ilustrasi 9 salah klasifikasi dari 2,046 sampel)**")
    fig_cm, ax_cm = plt.subplots(figsize=(6.4, 3.8))
    sns.heatmap(CONFUSION_MATRIX_TEST, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_cm)
    ax_cm.set_title("Matriks Konfusi Kelas Logat — SVM (RBF)", fontsize=11, fontweight="bold")
    st.pyplot(fig_cm, use_container_width=True)
    plt.close(fig_cm)

elif menu == "3. Prediksi Audio Interaktif":
    st.subheader("Prediksi Logat dan Gender Audio Menggunakan SVM")
    st.caption("Inferensi memakai pipeline tersimpan (`StandardScaler` + `SVC`) tanpa data leakage.")

    tab_upload, tab_record, tab_id = st.tabs(
        ["Unggah File Audio (.wav)", "Rekam Suara Langsung", "Berdasarkan Audio ID"]
    )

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
                            render_prediction_output(fitur, svm_logat, svm_gender)
                    except Exception as exc:
                        st.error(f"Gagal membaca file audio: {exc}")

    with tab_record:
        st.info("Klik ikon mikrofon untuk merekam tuturan bahasa Indonesia (2–5 detik), lalu klik berhenti.")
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
                            render_prediction_output(fitur, svm_logat, svm_gender)
                    except Exception as exc:
                        st.error(f"Gagal memproses rekaman: {exc}")

    with tab_id:
        has_feature_cols = feature_df is not None and all(c in feature_df.columns for c in feature_cols)
        if audio_index:
            id_options = sorted(audio_index.keys())
        elif has_feature_cols:
            id_options = feature_df["audio_id"].tolist()
        else:
            id_options = BUILTIN_ID_CATALOG["audio_id"].tolist()
            st.info(
                "Ribuan `.wav` tidak perlu di-upload ke GitHub. Untuk inferensi SVM langsung per Audio ID, "
                "export tabel fitur uji ke `fitur_mfcc_test.parquet` lalu upload ke repo."
            )

        selected_id = st.selectbox("Pilih Audio ID:", id_options)
        typed_id = st.text_input("Atau ketik Audio ID:", value=selected_id).strip()

        if st.button("Jalankan Prediksi ID", key="btn_pred_id", type="primary"):
            true_logat, true_gender = parse_id_metadata(typed_id)
            if typed_id in audio_index:
                file_path = audio_index[typed_id]
                st.audio(file_path)
                with st.spinner("Memuat rekaman, mengekstrak MFCC, dan memprediksi..."):
                    y, sr = librosa.load(file_path, sr=16000)
                    fitur = ekstrak_fitur_dari_audio(y, sr=sr)
                    render_prediction_output(
                        fitur,
                        svm_logat,
                        svm_gender,
                        true_logat=true_logat,
                        true_gender=true_gender,
                        source_note=f"Inferensi langsung dari file audio `{typed_id}`.",
                    )
            elif has_feature_cols and typed_id in set(feature_df["audio_id"]):
                row = feature_df.loc[feature_df["audio_id"] == typed_id].iloc[0]
                fitur = row[feature_cols].to_numpy(dtype=float)
                render_prediction_output(
                    fitur,
                    svm_logat,
                    svm_gender,
                    true_logat=true_logat,
                    true_gender=true_gender,
                    source_note=f"Inferensi SVM langsung dari vektor 80 MFCC tersimpan untuk `{typed_id}`.",
                )
            elif true_logat is not None:
                st.markdown(
                    f'<div class="status-banner">Metadata terbaca dari struktur ID `{typed_id}` (vektor MFCC belum terlampir).</div>',
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2)
                c1.metric("Logat dari Kode ID", MAPPING_LOGAT[true_logat])
                c2.metric("Gender dari Kode ID", MAPPING_GENDER.get(true_gender, "Tidak tercantum"))
            else:
                st.error("Format Audio ID tidak dikenali. Contoh valid: `ID2LM010R-0001`.")
