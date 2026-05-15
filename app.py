"""
app.py
------
Streamlit application for Online Gaming Engagement Level Prediction.
Covers: EDA, Data Preparation, Model Training, Evaluation, and Live Prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
from io import StringIO

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gaming Engagement Predictor",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour palette (matches original notebook) ────────────────────────────────
PALETTE = ["#667eea", "#f093fb", "#feca57", "#48dbfb", "#ff6b6b"]
sns.set_style("whitegrid")

# ── Import project modules ─────────────────────────────────────────────────────
from preprocessing import (
    run_pipeline,
    preprocess_input,
    DATASET_PATH,
    NUMERICAL_COLS,
    CATEGORICAL_FEATURES,
)
from model import (
    train_all_models,
    get_best_model,
    get_classification_report,
    get_confusion_matrix,
    get_feature_importance,
    cross_validate,
    tune_model,
    predict_single,
    save_model,
    load_model,
    MODEL_SAVE_PATH,
)


# ── Cached pipeline ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Memuat dan memproses dataset …")
def load_pipeline():
    return run_pipeline(DATASET_PATH)


@st.cache_resource(show_spinner="Melatih semua model … (ini mungkin beberapa menit)")
def cached_train(X_train_key, X_test_key):
    """Thin wrapper so Streamlit can cache the trained results."""
    (
        X_train, X_test,
        y_train, y_test,
        scaler, ordinal_encoder,
        feature_columns, cols_to_scale,
        df_raw, df_balanced,
    ) = st.session_state["pipeline"]
    return train_all_models(X_train, X_test, y_train, y_test)


# ── Sidebar navigation ─────────────────────────────────────────────────────────
def sidebar():
    st.sidebar.image(
        "https://img.icons8.com/fluency/96/controller.png", width=80
    )
    st.sidebar.title("🎮 Gaming Engagement")
    st.sidebar.markdown("**Prediksi Engagement Level Pemain Game Online**")
    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigasi",
        [
            "🏠 Beranda",
            "📊 EDA – Data Understanding",
            "⚙️ Data Preparation",
            "🤖 Modeling",
            "📈 Evaluasi",
            "🔮 Prediksi Baru",
        ],
    )

    st.sidebar.divider()
    st.sidebar.caption(
        "Tugas Akhir – Alif Ilham Rhamadan (2410512023)\nMachine Learning · 2025"
    )
    return page


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: BERANDA
# ═══════════════════════════════════════════════════════════════════════════════
def page_home():
    st.title("🎮 Prediksi Engagement Level Pemain Game Online")
    st.markdown(
        """
        Selamat datang di aplikasi **prediksi tingkat keterlibatan (engagement level)**
        pemain game online berbasis Machine Learning.

        Aplikasi ini membangun pipeline end-to-end mulai dari eksplorasi data hingga
        prediksi real-time, menggunakan dataset perilaku gaming yang mencakup
        lebih dari **40.000 pemain**.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Pemain", "40.034", help="Ukuran dataset asli")
    col2.metric("Fitur Input", "11", help="Setelah encoding & scaling")
    col3.metric("Target Kelas", "3", help="Low · Medium · High")

    st.markdown("---")

    st.subheader("📌 Alur Aplikasi")
    cols = st.columns(5)
    steps = [
        ("📊", "EDA", "Eksplorasi distribusi, korelasi, dan pola data"),
        ("⚙️", "Preprocessing", "Cleaning, encoding, scaling, train-test split"),
        ("🤖", "Modeling", "Latih 5 algoritma klasifikasi"),
        ("📈", "Evaluasi", "Confusion matrix, feature importance, CV"),
        ("🔮", "Prediksi", "Input data pemain baru → prediksi engagement"),
    ]
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div style="text-align:center;padding:16px;border-radius:12px;
                            background:#f8f9fa;border:1px solid #dee2e6">
                    <div style="font-size:2rem">{icon}</div>
                    <b>{title}</b><br>
                    <small style="color:#6c757d">{desc}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.info(
        "ℹ️  Gunakan **sidebar kiri** untuk berpindah antar halaman. "
        "Pipeline preprocessing & training di-*cache* agar navigasi tetap cepat.",
        icon="💡",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EDA
# ═══════════════════════════════════════════════════════════════════════════════
def page_eda(df_raw: pd.DataFrame):
    st.title("📊 Exploratory Data Analysis")
    st.markdown("Analisis distribusi, statistik deskriptif, dan korelasi antar fitur pada dataset **asli**.")

    # ── Overview ──────────────────────────────────────────────────────────────
    st.subheader("1. Gambaran Umum Dataset")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Baris", f"{df_raw.shape[0]:,}")
    col2.metric("Kolom", df_raw.shape[1])
    col3.metric("Missing Values", int(df_raw.isnull().sum().sum()))
    col4.metric("Duplikat", int(df_raw.duplicated().sum()))

    with st.expander("Lihat 5 baris pertama"):
        st.dataframe(df_raw.head(), use_container_width=True)

    with st.expander("Info tipe data"):
        buf = StringIO()
        df_raw.info(buf=buf)
        st.text(buf.getvalue())

    # ── Distribusi target ──────────────────────────────────────────────────────
    st.subheader("2. Distribusi Target Variable – Engagement Level")
    col1, col2 = st.columns(2)

    eng_counts = df_raw["EngagementLevel"].value_counts()

    with col1:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.pie(
            eng_counts,
            labels=eng_counts.index,
            autopct="%1.1f%%",
            colors=["#667eea", "#f093fb", "#feca57"],
            startangle=90,
        )
        ax.set_title("Distribusi Engagement Level (Asli)", fontweight="bold")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(5, 5))
        sns.countplot(
            data=df_raw, x="EngagementLevel",
            palette={"High": "#667eea", "Medium": "#f093fb", "Low": "#feca57"},
            order=["Low", "Medium", "High"], ax=ax,
        )
        ax.set_title("Count Plot – Engagement Level", fontweight="bold")
        ax.set_xlabel("Engagement Level")
        ax.set_ylabel("Count")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.dataframe(
        eng_counts.rename("Count")
        .to_frame()
        .assign(Pct=lambda d: (d["Count"] / d["Count"].sum() * 100).round(2)),
        use_container_width=True,
    )

    # ── Numerical distributions ───────────────────────────────────────────────
    st.subheader("3. Distribusi Fitur Numerik")
    num_cols = [c for c in NUMERICAL_COLS if c in df_raw.columns]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        axes[i].hist(df_raw[col], bins=30, color="#667eea", alpha=0.7, edgecolor="black")
        axes[i].set_title(f"Distribusi {col}", fontweight="bold")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Frequency")
    for j in range(len(num_cols), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # ── Boxplots ──────────────────────────────────────────────────────────────
    st.subheader("4. Boxplot – Deteksi Outliers")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        axes[i].boxplot(df_raw[col].dropna(), vert=True)
        axes[i].set_title(f"Boxplot {col}", fontweight="bold")
        axes[i].set_ylabel(col)
    for j in range(len(num_cols), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # ── Correlation heatmap ───────────────────────────────────────────────────
    st.subheader("5. Correlation Heatmap")
    corr_cols = num_cols + ["EngagementLevel_Encoded"]
    corr_cols_exist = [c for c in corr_cols if c in df_raw.columns]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        df_raw[corr_cols_exist].corr(),
        annot=True, fmt=".2f", cmap="coolwarm",
        center=0, square=True, linewidths=1, ax=ax,
    )
    ax.set_title("Correlation Heatmap – Numerical Features & Target (Encoded)", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.info(
        "💡 **Insight:** `SessionsPerWeek` dan `AvgSessionDurationMinutes` "
        "memiliki korelasi tertinggi dengan Engagement Level.",
        icon="📌",
    )

    # ── Feature vs Target ─────────────────────────────────────────────────────
    st.subheader("6. Fitur Utama vs Engagement Level")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, col in zip(axes, ["PlayTimeHours", "SessionsPerWeek", "AchievementsUnlocked"]):
        sns.boxplot(
            data=df_raw, x="EngagementLevel", y=col,
            order=["Low", "Medium", "High"],
            palette={"High": "#667eea", "Medium": "#f093fb", "Low": "#feca57"},
            ax=ax,
        )
        ax.set_title(f"{col} vs Engagement Level", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # ── Categorical distributions ─────────────────────────────────────────────
    st.subheader("7. Distribusi Fitur Kategorik")
    cat_cols_present = [c for c in CATEGORICAL_FEATURES if c in df_raw.columns]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    for i, col in enumerate(cat_cols_present):
        ct = pd.crosstab(df_raw[col], df_raw["EngagementLevel"])
        ct.plot(kind="bar", ax=axes[i], color=["#667eea", "#f093fb", "#feca57"],
                edgecolor="black", alpha=0.85)
        axes[i].set_title(f"{col} vs Engagement Level", fontweight="bold")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Count")
        axes[i].tick_params(axis="x", rotation=30)
    for j in range(len(cat_cols_present), len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DATA PREPARATION
# ═══════════════════════════════════════════════════════════════════════════════
def page_preparation(df_balanced, X_train, X_test, y_train, y_test, cols_to_scale):
    st.title("⚙️ Data Preparation")
    st.markdown("Langkah-langkah preprocessing sebelum data dimasukkan ke model.")

    steps = {
        "1. Undersampling": (
            "Kelas **Medium** (dominan) di-downsample menjadi **12.000 sampel** "
            "agar dataset seimbang dengan kelas High dan Low."
        ),
        "2. Missing Value Handling": (
            "Numerik → diisi dengan **median**, Kategorik → diisi dengan **modus**."
        ),
        "3. Outlier Handling (IQR Capping)": (
            "Outliers di-*cap* menggunakan batas IQR × 1.5 (Winsorization), "
            "sehingga pemain pro tetap dipertahankan namun tidak mendistorsi model."
        ),
        "4. One-Hot Encoding": (
            "Fitur kategorik (Gender, Location, GameGenre, GameDifficulty) "
            "diubah menjadi variabel dummy dengan `drop_first=True`."
        ),
        "5. Train-Test Split": "80% training · 20% testing · `stratify=y` · `random_state=42`.",
        "6. Feature Scaling (StandardScaler)": (
            "Fitur numerik di-*scale* ke mean=0, std=1. "
            f"Kolom yang di-scale: `{', '.join(cols_to_scale)}`."
        ),
    }

    for title, desc in steps.items():
        with st.expander(title, expanded=True):
            st.markdown(desc)

    st.divider()
    st.subheader("Ringkasan Hasil Preprocessing")

    col1, col2, col3 = st.columns(3)
    col1.metric("Training Samples", f"{len(X_train):,}")
    col2.metric("Testing Samples", f"{len(X_test):,}")
    col3.metric("Jumlah Fitur (setelah OHE)", X_train.shape[1])

    # Class distribution after balancing
    st.subheader("Distribusi Kelas Setelah Undersampling")
    dist = df_balanced["EngagementLevel"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(dist.index, dist.values, color=PALETTE[:3], edgecolor="black", alpha=0.85)
    for bar, val in zip(bars, dist.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f"{val:,}", ha="center", va="bottom", fontweight="bold")
    ax.set_title("Distribusi Engagement Level (Setelah Undersampling)", fontweight="bold")
    ax.set_ylabel("Count")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # Show sample of processed features
    st.subheader("Contoh Data Training (5 baris pertama)")
    st.dataframe(
        pd.DataFrame(X_train).head().assign(target=y_train.values[:5]),
        use_container_width=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MODELING
# ═══════════════════════════════════════════════════════════════════════════════
def page_modeling(results: dict):
    st.title("🤖 Modeling")
    st.markdown(
        "Lima algoritma dilatih dan dibandingkan: "
        "**Random Forest, XGBoost, Logistic Regression, SVM, Decision Tree**."
    )

    best_name, best_model, best_acc = get_best_model(results)

    # Summary table
    summary = pd.DataFrame(
        [
            {
                "Model": name,
                "Accuracy": f"{res['accuracy']:.4f}",
                "Training Time (s)": f"{res['training_time']:.2f}",
            }
            for name, res in results.items()
        ]
    ).sort_values("Accuracy", ascending=False).reset_index(drop=True)

    st.dataframe(summary, use_container_width=True)

    st.success(f"🏆 **Model Terbaik: {best_name}** dengan Accuracy **{best_acc:.4f}**")

    # Bar chart comparison
    st.subheader("Perbandingan Accuracy Semua Model")
    model_names = list(results.keys())
    accuracies = [results[n]["accuracy"] for n in model_names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(model_names, accuracies, color=PALETTE, alpha=0.85, edgecolor="black")
    for bar, acc in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{acc:.4f}", ha="center", va="bottom", fontweight="bold",
        )
    ax.set_title("Perbandingan Accuracy – Semua Model", fontsize=14, fontweight="bold")
    ax.set_ylabel("Accuracy")
    ax.set_ylim([0, 1.12])
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.markdown("---")
    st.markdown(
        """
        **Catatan Teknis:**
        - Semua model menggunakan parameter default kecuali `random_state=42` dan `n_estimators=100`.
        - SVM menggunakan kernel RBF dengan `probability=True` untuk mendapatkan probabilitas prediksi.
        - Training menggunakan 80% data yang sudah di-balance dan di-scale.
        """
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: EVALUASI
# ═══════════════════════════════════════════════════════════════════════════════
def page_evaluation(
    results, X_train, X_test, y_train, y_test,
    ordinal_encoder, feature_columns, cols_to_scale,
    scaler,
):
    st.title("📈 Evaluasi Model")

    best_name, best_model, best_acc = get_best_model(results)
    y_pred_best = results[best_name]["predictions"]
    target_names = list(ordinal_encoder.categories_[0])

    st.markdown(f"Evaluasi detail untuk model terbaik: **{best_name}**")

    # ── Classification Report ──────────────────────────────────────────────────
    st.subheader("1. Classification Report")
    report_str = get_classification_report(y_test, y_pred_best, target_names)
    st.code(report_str, language="text")

    # ── Confusion Matrix ───────────────────────────────────────────────────────
    st.subheader("2. Confusion Matrix")
    cm = get_confusion_matrix(y_test, y_pred_best)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=target_names, yticklabels=target_names,
        cbar_kws={"label": "Count"}, ax=ax,
    )
    ax.set_title(f"Confusion Matrix – {best_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # ── Feature Importance ─────────────────────────────────────────────────────
    st.subheader("3. Feature Importance")
    fi_df = get_feature_importance(best_model, feature_columns)
    if fi_df.empty:
        st.info("Model ini tidak memiliki feature importance.")
    else:
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(fi_df["Feature"], fi_df["Importance"], color="#667eea", alpha=0.85)
        ax.set_xlabel("Importance Score")
        ax.set_title(f"Top {len(fi_df)} Feature Importance – {best_name}", fontweight="bold")
        ax.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.dataframe(fi_df, use_container_width=True)
        st.success(
            "💡 **Insight:** `SessionsPerWeek` dan `AvgSessionDurationMinutes` "
            "adalah faktor paling dominan dalam menentukan engagement level."
        )

    # ── Cross-Validation ───────────────────────────────────────────────────────
    st.subheader("4. Cross-Validation (5-Fold)")
    with st.spinner("Menjalankan cross-validation …"):
        # Rebuild full scaled dataset for CV
        from preprocessing import run_pipeline
        (
            Xtr, Xte, ytr, yte, sc, oe, fc, cts, _, _
        ) = run_pipeline(DATASET_PATH)

        X_full = pd.concat([Xtr, Xte])
        y_full = pd.concat([ytr, yte])
        cv_result = cross_validate(best_model, X_full, y_full)

    col1, col2, col3 = st.columns(3)
    col1.metric("Mean CV Accuracy", f"{cv_result['mean']:.4f}")
    col2.metric("Std Dev", f"{cv_result['std']:.4f}")
    col3.metric(
        "95% CI",
        f"[{cv_result['ci_lower']:.4f}, {cv_result['ci_upper']:.4f}]",
    )

    cv_df = pd.DataFrame(
        {"Fold": [f"Fold {i+1}" for i in range(len(cv_result['scores']))],
         "Accuracy": cv_result["scores"]}
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(cv_df["Fold"], cv_df["Accuracy"], color="#667eea", alpha=0.85, edgecolor="black")
    ax.axhline(cv_result["mean"], color="red", linestyle="--", label=f"Mean = {cv_result['mean']:.4f}")
    ax.set_title("Cross-Validation Scores (5-Fold)", fontweight="bold")
    ax.set_ylabel("Accuracy")
    ax.set_ylim([0.85, 1.0])
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # ── Hyperparameter Tuning ──────────────────────────────────────────────────
    st.subheader("5. Hyperparameter Tuning (GridSearchCV)")
    if best_name not in ("Random Forest", "XGBoost"):
        st.info(f"Hyperparameter tuning tidak didefinisikan untuk {best_name}.")
    else:
        if st.button(f"🔧 Jalankan GridSearchCV untuk {best_name}"):
            with st.spinner("Grid search sedang berjalan … (ini memerlukan waktu)"):
                tuning = tune_model(
                    best_model, best_name,
                    X_train, y_train, X_test, y_test,
                )
            if "error" in tuning:
                st.error(tuning["error"])
            else:
                st.success("GridSearchCV selesai!")
                col1, col2, col3 = st.columns(3)
                col1.metric("Accuracy Sebelum", f"{tuning['accuracy_before']:.4f}")
                col2.metric("Accuracy Setelah", f"{tuning['accuracy_after']:.4f}")
                col3.metric(
                    "Improvement",
                    f"{tuning['improvement']:+.4f}",
                    delta_color="normal",
                )
                st.json(tuning["best_params"])


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDIKSI BARU
# ═══════════════════════════════════════════════════════════════════════════════
def page_prediction(
    best_model,
    best_name: str,
    scaler,
    ordinal_encoder,
    feature_columns: list,
    cols_to_scale: list,
):
    st.title("🔮 Prediksi Engagement Level Pemain Baru")
    st.markdown(
        f"Masukkan data pemain baru dan model **{best_name}** akan "
        "memprediksi tingkat engagement-nya."
    )

    with st.form("prediction_form"):
        st.subheader("📝 Input Data Pemain")
        col1, col2 = st.columns(2)

        with col1:
            age = st.slider("Umur", 10, 60, 25)
            play_time = st.number_input("PlayTimeHours (total jam bermain)", 0.0, 50.0, 5.5, step=0.5)
            in_game_purchases = st.selectbox("InGamePurchases", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
            sessions = st.slider("SessionsPerWeek (sesi per minggu)", 1, 30, 10)
            avg_duration = st.slider("AvgSessionDurationMinutes (menit per sesi)", 10, 300, 90)

        with col2:
            player_level = st.slider("PlayerLevel", 1, 100, 30)
            achievements = st.slider("AchievementsUnlocked", 0, 300, 50)
            gender = st.selectbox("Gender", ["Male", "Female"])
            location = st.selectbox("Location", ["USA", "Europe", "Asia", "Other"])
            genre = st.selectbox("GameGenre", ["Action", "RPG", "Strategy", "Sports", "Simulation"])
            difficulty = st.selectbox("GameDifficulty", ["Easy", "Medium", "Hard"])

        submitted = st.form_submit_button("🚀 Prediksi!", use_container_width=True)

    if submitted:
        raw_input = {
            "Age": age,
            "PlayTimeHours": play_time,
            "InGamePurchases": in_game_purchases,
            "SessionsPerWeek": sessions,
            "AvgSessionDurationMinutes": avg_duration,
            "PlayerLevel": player_level,
            "AchievementsUnlocked": achievements,
            "Gender": gender,
            "Location": location,
            "GameGenre": genre,
            "GameDifficulty": difficulty,
        }

        processed = preprocess_input(raw_input, scaler, feature_columns, cols_to_scale)
        result = predict_single(best_model, processed, ordinal_encoder)

        label = result["label"]
        proba = result["probabilities"]

        # Colour & emoji per label
        label_style = {
            "High":   ("🔥", "#667eea", "#eef0ff"),
            "Medium": ("⚡", "#f093fb", "#fdf0ff"),
            "Low":    ("💤", "#feca57", "#fffbec"),
        }
        emoji, color, bg = label_style.get(label, ("❓", "#aaa", "#fff"))

        st.markdown("---")
        st.markdown(
            f"""
            <div style="text-align:center;padding:32px;border-radius:16px;
                        background:{bg};border:2px solid {color}">
                <div style="font-size:3rem">{emoji}</div>
                <h2 style="color:{color};margin:8px 0">Engagement Level: {label}</h2>
                <p style="color:#555">Model: {best_name}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if proba:
            st.markdown("### Probabilitas per Kelas")
            cols = st.columns(3)
            for col, (cls, p) in zip(cols, proba.items()):
                em, clr, _ = label_style.get(cls, ("❓", "#aaa", "#fff"))
                col.metric(f"{em} {cls}", f"{p:.1%}")

            fig, ax = plt.subplots(figsize=(6, 3))
            classes = list(proba.keys())
            probs = list(proba.values())
            bars = ax.barh(classes, probs, color=[label_style[c][1] for c in classes],
                           alpha=0.85, edgecolor="black")
            for bar, p in zip(bars, probs):
                ax.text(p + 0.01, bar.get_y() + bar.get_height() / 2,
                        f"{p:.1%}", va="center", fontweight="bold")
            ax.set_xlim(0, 1.15)
            ax.set_xlabel("Probabilitas")
            ax.set_title("Distribusi Probabilitas Prediksi", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        st.markdown("---")
        st.markdown("**Detail Input Pemain:**")
        st.json(raw_input)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    page = sidebar()

    # Load pipeline (cached)
    if "pipeline" not in st.session_state:
        st.session_state["pipeline"] = load_pipeline()

    (
        X_train, X_test,
        y_train, y_test,
        scaler, ordinal_encoder,
        feature_columns, cols_to_scale,
        df_raw, df_balanced,
    ) = st.session_state["pipeline"]

    # Train models (cached via resource)
    if "results" not in st.session_state:
        with st.spinner("Melatih model … harap tunggu"):
            st.session_state["results"] = train_all_models(
                X_train, X_test, y_train, y_test
            )
    results = st.session_state["results"]
    best_name, best_model, best_acc = get_best_model(results)

    # ── Route to page ──────────────────────────────────────────────────────────
    if page == "🏠 Beranda":
        page_home()

    elif page == "📊 EDA – Data Understanding":
        page_eda(df_raw)

    elif page == "⚙️ Data Preparation":
        page_preparation(df_balanced, X_train, X_test, y_train, y_test, cols_to_scale)

    elif page == "🤖 Modeling":
        page_modeling(results)

    elif page == "📈 Evaluasi":
        page_evaluation(
            results, X_train, X_test, y_train, y_test,
            ordinal_encoder, feature_columns, cols_to_scale, scaler,
        )

    elif page == "🔮 Prediksi Baru":
        page_prediction(
            best_model, best_name,
            scaler, ordinal_encoder,
            feature_columns, cols_to_scale,
        )


if __name__ == "__main__":
    main()
