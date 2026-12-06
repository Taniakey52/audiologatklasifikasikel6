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
    page_title="Klasifikasi Logat & Gender Nusantara — SVM",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
FOLDER_CANDIDATES = ("ID 2", "ID2", "id2", "id 2", "models", "assets")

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

BUILTIN_ID_CATALOG = [
    "ID2LM010R-0001",
    "ID2LF014R-0012",
    "ID2SM008R-0025",
    "ID2SF011R-0040",
    "ID2MM005R-0018",
    "ID2MF009R-0033",
    "ID2JM004R-0009",
    "ID2JF007R-0021",
    "ID2TM003R-0015",
    "ID2TF006R-0027",
]

DF_DIST = pd.DataFrame(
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
DF_DIST["Total"] = DF_DIST["Jumlah Train"] + DF_DIST["Jumlah Test"]

REPORT_DF = pd.DataFrame(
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

COMP_DF = pd.DataFrame(
    {
        "Model": ["SVM (RBF)", "MLP Neural Net", "Random Forest", "KNN"],
        "Akurasi (%)": [99.56, 99.32, 98.48, 97.61],
    }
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


def find_data_dirs() -> list[Path]:
    dirs = [BASE_DIR]
    wanted = {name.lower() for name in FOLDER_CANDIDATES}
    for name in FOLDER_CANDIDATES:
        candidate = BASE_DIR / name
        if candidate.is_dir() and candidate not in dirs:
            dirs.append(candidate)
    for child in BASE_DIR.iterdir():
        if child.is_dir() and child.name.lower() in wanted and child not in dirs:
            dirs.append(child)
    return dirs


def resolve_asset(*names: str) -> str | None:
    wanted = {n.lower() for n in names}
    for folder in find_data_dirs():
        for name in names:
            direct = folder / name
            if direct.is_file():
                return str(direct)
        for item in folder.iterdir():
            if item.is_file() and item.name.lower() in wanted:
                return str(item)
    return None


MODEL_LOGAT_PATH = resolve_asset("model_svm_logat.pkl")
MODEL_GENDER_PATH = resolve_asset("model_svm_gender.pkl")
HEADER_IMAGE_PATH = resolve_asset(
    "header_dashboard.JPEG", "header_dashboard.jpeg", "header_dashboard.jpg", "header_dashboard.png"
)
FEATURE_TABLE_PATH = resolve_asset("fitur_mfcc_test.parquet", "fitur_mfcc_test.csv")

st.markdown(
    """
    <style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none;
    }
    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(224, 242, 254, 0.85) 0%, rgba(250, 248, 245, 0) 40%),
            radial-gradient(circle at 95% 4%, rgba(254, 243, 199, 0.8) 0%, rgba(250, 248, 245, 0) 36%),
            #faf8f5;
        color: #1e293b;
    }
    .block-container {
        max-width: 1240px;
        padding-top: 1.3rem;
        padding-bottom: 2.8rem;
    }
    .hero-shell {
        background: linear-gradient(125deg, #0f172a 0%, #1e3a8a 62%, #1d4ed8 100%);
        border-radius: 18px;
        border-bottom: 5px solid #d97706;
        padding: 24px 28px;
        margin-bottom: 14px;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.14);
    }
    .hero-kicker {
        display: inline-block;
        background: rgba(252, 211, 77, 0.16);
        border: 1px solid rgba(252, 211, 77, 0.45);
        color: #fde68a;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 4px 10px;
        border-radius: 999px;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 1.72rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.2;
        margin: 0 0 8px 0;
    }
    .hero-sub {
        font-size: 0.94rem;
        color: #e2e8f0;
        margin: 0;
        line-height: 1.5;
    }
    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 14px;
    }
    .chip {
        font-size: 0.78rem;
        font-weight: 600;
        padding: 4px 11px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.14);
        color: #f8fafc;
        border: 1px solid rgba(255, 255, 255, 0.24);
    }
    .chip-gold {
        background: rgba(245, 158, 11, 0.22);
        border-color: rgba(252, 211, 77, 0.55);
        color: #fef3c7;
    }
    div.stButton > button {
        border-radius: 12px;
        font-weight: 700;
        padding: 0.58rem 0.95rem;
        transition: all 0.16s ease;
    }
    div.stButton > button[kind="secondary"] {
        background: #ffffff;
        color: #1e293b;
        border: 1.5px solid #cbd5e1;
    }
    div.stButton > button[kind="secondary"]:hover {
        border-color: #1e3a8a;
        color: #1e3a8a;
        background: #eff6ff;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1e3a8a 0%, #1d4ed8 100%);
        color: #ffffff;
        border: 1.5px solid #1e3a8a;
        box-shadow: 0 6px 14px rgba(30, 58, 138, 0.22);
    }
    .section-card {
        background: #ffffff;
        border: 1px solid #dbe4ee;
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 14px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }
    .section-title {
        font-size: 1.08rem;
        font-weight: 800;
        color: #0f172a;
        margin: 0 0 4px 0;
    }
    .section-note {
        font-size: 0.88rem;
        color: #475569;
        margin: 0;
        line-height: 1.5;
    }
    .pred-card {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-top: 4px solid #1e3a8a;
        border-radius: 14px;
        padding: 15px 18px;
        margin-bottom: 12px;
    }
    .pred-card-gold {
        border-top-color: #b45309;
    }
    .pred-card-teal {
        border-top-color: #0f766e;
    }
    .pred-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
    }
    .pred-value {
        font-size: 1.38rem;
        font-weight: 800;
        color: #0f172a;
        margin-top: 4px;
    }
    .status-banner {
        background: #ecfdf5;
        border: 1px solid #a7f3d0;
        border-left: 5px solid #0f766e;
        color: #064e3b;
        border-radius: 10px;
        padding: 11px 14px;
        font-weight: 600;
        margin: 10px 0 14px 0;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dbe4ee;
        border-top: 4px solid #1e3a8a;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetric"] label {
        color: #475569 !important;
        font-weight: 700;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-weight: 800;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #dbe4ee;
        border-radius: 12px;
        overflow: hidden;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background: #f1f5f9;
        color: #334155;
        font-weight: 700;
        border-radius: 10px 10px 0 0;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff !important;
        color: #1e3a8a !important;
        border-bottom: 3px solid #d97706;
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
            "grid.alpha": 0.85,
        }
    )


set_light_matplotlib_style()


@st.cache_resource
def load_svm_model(model_path: str | None):
    if model_path and os.path.isfile(model_path):
        return joblib.load(model_path)
    return None


@st.cache_data
def build_audio_index() -> dict:
    index_map = {}
    for folder in find_data_dirs():
        for p in glob.glob(os.path.join(str(folder), "**", "*.wav"), recursive=True):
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
    return np.hstack([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])


def class_confidence_table(model, fitur: np.ndarray, mapping: dict, label_col: str):
    classes = list(model.classes_)
    labels = [mapping.get(c, str(c)) for c in classes]

    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba([fitur])[0]
            return (
                pd.DataFrame({label_col: labels, "Probabilitas": np.round(probs, 4)})
                .sort_values("Probabilitas", ascending=False),
                "Probabilitas",
            )
        except Exception:
            pass

    if hasattr(model, "decision_function"):
        scores = np.ravel(model.decision_function([fitur]))
        if len(classes) == 2 and scores.size == 1:
            scores = np.array([-scores[0], scores[0]], dtype=float)
        if scores.size == len(classes):
            shifted = scores - np.max(scores)
            rel_score = np.exp(shifted) / np.sum(np.exp(shifted))
            return (
                pd.DataFrame({label_col: labels, "Skor Relatif": np.round(rel_score, 4)})
                .sort_values("Skor Relatif", ascending=False),
                "Skor Relatif",
            )
    return None, None


def plot_mfcc_profile(fitur: np.ndarray):
    n_coef = len(fitur) // 2
    means = fitur[:n_coef]
    stds = fitur[n_coef:]
    idx = np.arange(1, n_coef + 1)

    fig, ax = plt.subplots(figsize=(8.0, 2.7))
    ax.plot(idx, means, color="#1e3a8a", linewidth=2.1, label="Mean MFCC")
    ax.fill_between(idx, means - stds, means + stds, color="#fde68a", alpha=0.55, label="±1 Std Dev")
    ax.set_title("Profil 80 Fitur MFCC (40 Mean dan ±1 Std Dev)", fontsize=10.5, fontweight="bold")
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
    source_note: str = "Ekstraksi 80 fitur MFCC dan inferensi SVM selesai.",
):
    pred_logat_code = svm_logat.predict([fitur])[0]
    pred_logat_label = MAPPING_LOGAT.get(pred_logat_code, f"Kode {pred_logat_code}")

    if svm_gender is not None:
        pred_gender_code = svm_gender.predict([fitur])[0]
        pred_gender_label = MAPPING_GENDER.get(pred_gender_code, f"Kode {pred_gender_code}")
    elif true_gender in MAPPING_GENDER:
        pred_gender_label = f"{MAPPING_GENDER[true_gender]} (dari ID)"
    else:
        pred_gender_label = "Model gender belum terbaca"

    st.markdown(f'<div class="status-banner">{source_note}</div>', unsafe_allow_html=True)

    cards = [
        ("Prediksi Logat (SVM)", pred_logat_label, "pred-card"),
        ("Prediksi Gender (SVM)", pred_gender_label, "pred-card pred-card-gold"),
    ]
    if true_logat is not None:
        cards.append(("Referensi Kode ID", MAPPING_LOGAT.get(true_logat, true_logat), "pred-card pred-card-teal"))

    cols = st.columns(len(cards))
    for col, (lbl, val, cls) in zip(cols, cards):
        col.markdown(
            f'<div class="{cls}"><div class="pred-label">{lbl}</div><div class="pred-value">{val}</div></div>',
            unsafe_allow_html=True,
        )

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        df_logat, val_col = class_confidence_table(svm_logat, fitur, MAPPING_LOGAT, "Kelas Logat")
        if df_logat is not None:
            st.markdown(f"**{val_col} Kelas Logat**")
            st.dataframe(df_logat, use_container_width=True, hide_index=True)
            fig, ax = plt.subplots(figsize=(5.4, 2.7))
            sns.barplot(data=df_logat, x=val_col, y="Kelas Logat", color="#1e3a8a", ax=ax)
            ax.set_xlim(0, 1.05)
            ax.grid(axis="x")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    with c_right:
        if svm_gender is not None:
            df_gender, g_col = class_confidence_table(svm_gender, fitur, MAPPING_GENDER, "Kelas Gender")
            if df_gender is not None:
                st.markdown(f"**{g_col} Kelas Gender**")
                st.dataframe(df_gender, use_container_width=True, hide_index=True)
                fig, ax = plt.subplots(figsize=(5.4, 2.7))
                sns.barplot(data=df_gender, x=g_col, y="Kelas Gender", color="#b45309", ax=ax)
                ax.set_xlim(0, 1.05)
                ax.grid(axis="x")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

    plot_mfcc_profile(fitur)


svm_logat = load_svm_model(MODEL_LOGAT_PATH)
svm_gender = load_svm_model(MODEL_GENDER_PATH)
audio_index = build_audio_index()
feature_df = load_feature_table(FEATURE_TABLE_PATH)
feature_cols = [f"f{i}" for i in range(80)]

if HEADER_IMAGE_PATH and os.path.isfile(HEADER_IMAGE_PATH):
    st.image(HEADER_IMAGE_PATH, use_container_width=True)

logat_folder = Path(MODEL_LOGAT_PATH).parent.name if MODEL_LOGAT_PATH else "Belum ketemu"
gender_folder = Path(MODEL_GENDER_PATH).parent.name if MODEL_GENDER_PATH else "Belum ketemu"

st.markdown(
    f"""
    <div class="hero-shell">
        <div class="hero-kicker">Magister Statistika ITS · Analisis Data Lanjut</div>
        <h1 class="hero-title">Klasifikasi Logat &amp; Gender Nusantara (SVM)</h1>
        <p class="hero-sub">
            Ekstraksi 80 fitur MFCC (40 Mean + 40 Std Dev) pada tuturan bahasa Indonesia ·
            Ayuning Maretania Qurbani (NRP 6003252001)
        </p>
        <div class="chip-row">
            <span class="chip">Model Logat: {logat_folder}</span>
            <span class="chip chip-gold">Model Gender: {gender_folder}</span>
            <span class="chip">Audio Terindeks: {len(audio_index):,} .wav</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Bar tombol navigasi di bagian atas
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "prediksi"

nav_items = [
    ("prediksi", "Uji Audio Interaktif"),
    ("evaluasi", "Evaluasi Model SVM"),
    ("sebaran", "Sebaran Data Logat"),
]
nav_cols = st.columns(len(nav_items), gap="small")
for col, (page_key, label) in zip(nav_cols, nav_items):
    btn_type = "primary" if st.session_state["active_page"] == page_key else "secondary"
    if col.button(label, key=f"nav_{page_key}", use_container_width=True, type=btn_type):
        st.session_state["active_page"] = page_key
        st.rerun()

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

if svm_logat is None:
    detected_dirs = [p.name for p in find_data_dirs()]
    st.error(
        f"`model_svm_logat.pkl` belum terbaca. Folder yang diperiksa: `{detected_dirs}`."
    )
    st.stop()

active_page = st.session_state["active_page"]

if active_page == "prediksi":
    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">Prediksi Logat dan Gender dari Suara</div>
            <p class="section-note">
                Sinyal dipangkas dari jeda diam, diubah ke 40 koefisien MFCC (16 kHz), lalu diringkas
                menjadi 80 fitur sebelum masuk ke pipeline <code>StandardScaler</code> + <code>SVC</code>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_record, tab_upload, tab_id = st.tabs(
        ["Rekam Suara", "Unggah .wav", "Cek Audio ID"]
    )

    with tab_record:
        recorded_audio = st.audio_input("Rekam tuturan bahasa Indonesia (2–5 detik):")
        if recorded_audio is not None:
            st.audio(recorded_audio)
            if st.button("Prediksi Rekaman", key="btn_pred_record", type="primary"):
                with st.spinner("Mengekstrak MFCC dan menjalankan SVM..."):
                    try:
                        y, sr = load_audio_bytes(recorded_audio, sr=16000)
                        if len(y) == 0:
                            st.error("Audio rekaman kosong. Ulangi perekaman.")
                        else:
                            fitur = ekstrak_fitur_dari_audio(y, sr=sr)
                            render_prediction_output(fitur, svm_logat, svm_gender)
                    except Exception as exc:
                        st.error(f"Gagal memproses rekaman: {exc}")

    with tab_upload:
        uploaded_file = st.file_uploader("Pilih file .wav:", type=["wav"])
        if uploaded_file is not None:
            st.audio(uploaded_file)
            if st.button("Prediksi File", key="btn_pred_upload", type="primary"):
                with st.spinner("Mengekstrak MFCC dan menjalankan SVM..."):
                    try:
                        y, sr = load_audio_bytes(uploaded_file, sr=16000)
                        if len(y) == 0:
                            st.error("Isi audio kosong.")
                        else:
                            fitur = ekstrak_fitur_dari_audio(y, sr=sr)
                            render_prediction_output(fitur, svm_logat, svm_gender)
                    except Exception as exc:
                        st.error(f"Gagal membaca file audio: {exc}")

    with tab_id:
        has_feature_cols = feature_df is not None and all(c in feature_df.columns for c in feature_cols)
        if audio_index:
            id_options = sorted(audio_index.keys())
        elif has_feature_cols:
            id_options = feature_df["audio_id"].tolist()
        else:
            id_options = BUILTIN_ID_CATALOG
            st.info(
                "Ribuan `.wav` tidak perlu di-upload. Taruh `fitur_mfcc_test.parquet` di folder "
                "`ID 2` bila ingin inferensi SVM langsung untuk semua 2.046 Audio ID uji."
            )

        c_pick, c_text = st.columns(2)
        with c_pick:
            selected_id = st.selectbox("Pilih contoh Audio ID:", id_options)
        with c_text:
            typed_id = st.text_input("Atau ketik Audio ID:", value=selected_id).strip()

        if st.button("Prediksi Audio ID", key="btn_pred_id", type="primary"):
            true_logat, true_gender = parse_id_metadata(typed_id)
            if typed_id in audio_index:
                file_path = audio_index[typed_id]
                st.audio(file_path)
                with st.spinner("Memuat audio dan menjalankan SVM..."):
                    y, sr = librosa.load(file_path, sr=16000)
                    fitur = ekstrak_fitur_dari_audio(y, sr=sr)
                    render_prediction_output(
                        fitur,
                        svm_logat,
                        svm_gender,
                        true_logat=true_logat,
                        true_gender=true_gender,
                        source_note=f"Inferensi langsung dari `{Path(file_path).name}`.",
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
                    source_note=f"Inferensi SVM dari 80 fitur MFCC tersimpan untuk `{typed_id}`.",
                )
            elif true_logat is not None:
                c1, c2 = st.columns(2)
                c1.markdown(
                    f'<div class="pred-card"><div class="pred-label">Logat dari Kode ID</div><div class="pred-value">{MAPPING_LOGAT[true_logat]}</div></div>',
                    unsafe_allow_html=True,
                )
                c2.markdown(
                    f'<div class="pred-card pred-card-gold"><div class="pred-label">Gender dari Kode ID</div><div class="pred-value">{MAPPING_GENDER.get(true_gender, "Tidak tercantum")}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.error("Format Audio ID tidak dikenali. Contoh valid: `ID2LM010R-0001`.")

elif active_page == "evaluasi":
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Akurasi Test (Logat)", "99.56%")
    m2.metric("Akurasi Train (Logat)", "100.00%")
    m3.metric("Macro F1-Score", "0.9950")
    m4.metric("Kernel & C", "RBF · C = 5.0")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    col_rep, col_cmp = st.columns([1.2, 1], gap="large")
    with col_rep:
        st.markdown("**Classification Report Kelas Logat (n = 2.046)**")
        st.dataframe(REPORT_DF, use_container_width=True, hide_index=True)

    with col_cmp:
        st.markdown("**Perbandingan Akurasi Uji Antar Model**")
        fig, ax = plt.subplots(figsize=(6, 3.4))
        colors = ["#1e3a8a", "#0f766e", "#b45309", "#64748b"]
        sns.barplot(data=COMP_DF, x="Akurasi (%)", y="Model", palette=colors, ax=ax)
        ax.set_xlim(95, 100.3)
        ax.grid(axis="x")
        for idx_bar, val in enumerate(COMP_DF["Akurasi (%)"]):
            ax.text(val + 0.08, idx_bar, f"{val:.2f}%", va="center", fontweight="bold", fontsize=9.5)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("**Matriks Konfusi Data Uji — SVM (RBF)**")
    fig_cm, ax_cm = plt.subplots(figsize=(6.5, 3.6))
    sns.heatmap(CONFUSION_MATRIX_TEST, annot=True, fmt="d", cmap="YlGnBu", cbar=False, ax=ax_cm)
    st.pyplot(fig_cm, use_container_width=True)
    plt.close(fig_cm)

else:
    k1, k2, k3 = st.columns(3)
    k1.metric("Data Latih", "8.184 sampel")
    k2.metric("Data Uji", "2.046 sampel")
    k3.metric("Dimensi Fitur", "80 MFCC")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    split_mode = st.radio("Tampilkan split:", ["Data Latih", "Data Uji", "Gabungan"], horizontal=True)
    y_col = {"Data Latih": "Jumlah Train", "Data Uji": "Jumlah Test", "Gabungan": "Total"}[split_mode]

    col_left, col_right = st.columns([1.1, 1.3], gap="large")
    with col_left:
        st.dataframe(DF_DIST, use_container_width=True, hide_index=True)

    with col_right:
        fig, ax = plt.subplots(figsize=(6.4, 3.7))
        bar_palette = ["#1e3a8a", "#0f766e", "#b45309", "#2563eb", "#64748b"]
        sns.barplot(data=DF_DIST, x="Kode", y=y_col, palette=bar_palette, ax=ax)
        ax.set_title(f"Sebaran Sampel ({split_mode}) per Logat", fontsize=11, fontweight="bold")
        ax.set_xlabel("Kode Logat")
        ax.set_ylabel("Jumlah Sampel")
        ax.grid(axis="y")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
