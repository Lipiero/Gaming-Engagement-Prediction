# 🎮 Prediksi Engagement Level Pemain Game Online

Aplikasi Streamlit berbasis Machine Learning untuk memprediksi **tingkat keterlibatan (engagement level)** pemain game online — apakah **Low**, **Medium**, atau **High** — berdasarkan perilaku bermain mereka.

> **Tugas Akhir** · Alif Ilham Rhamadan · NIM 2410512023 · Machine Learning 2025

---

## 📋 Deskripsi Proyek

Dataset berisi **40.034 entri** perilaku pemain game online dengan 12 fitur input (numerik & kategorik). Model terbaik yang dipilih adalah **XGBoost** dengan akurasi ~90.9% berdasarkan cross-validation 5-fold.

### Fitur Input
| Fitur | Tipe | Keterangan |
|---|---|---|
| Age | Numerik | Umur pemain |
| PlayTimeHours | Numerik | Total jam bermain |
| InGamePurchases | Biner | Apakah melakukan pembelian in-game |
| SessionsPerWeek | Numerik | Jumlah sesi bermain per minggu |
| AvgSessionDurationMinutes | Numerik | Rata-rata durasi sesi (menit) |
| PlayerLevel | Numerik | Level karakter dalam game |
| AchievementsUnlocked | Numerik | Jumlah pencapaian yang dibuka |
| Gender | Kategorik | Male / Female |
| Location | Kategorik | USA / Europe / Asia / Other |
| GameGenre | Kategorik | Action / RPG / Strategy / Sports / Simulation |
| GameDifficulty | Kategorik | Easy / Medium / Hard |

### Target Variable
`EngagementLevel` → **Low** (0) · **Medium** (1) · **High** (2)

---

## 🗂️ Struktur Folder

```
gaming_engagement_app/
│
├── app.py                              # Aplikasi Streamlit utama
├── preprocessing.py                    # Pipeline preprocessing data
├── model.py                            # Training, evaluasi, dan prediksi model
├── requirements.txt                    # Dependensi Python
├── online_gaming_behavior_dataset.csv  # Dataset
└── README.md                           # Dokumentasi ini
```

---

## ⚙️ Pipeline Preprocessing

1. **Undersampling** — Kelas `Medium` di-downsample ke 12.000 sampel agar seimbang
2. **Missing Value Handling** — Median (numerik) / Modus (kategorik)
3. **Outlier Handling** — IQR Capping (Winsorization ×1.5)
4. **One-Hot Encoding** — Gender, Location, GameGenre, GameDifficulty
5. **Train-Test Split** — 80/20 dengan stratifikasi
6. **StandardScaler** — Scaling semua fitur numerik

---

## 🤖 Model yang Dilatih

| Model | Keterangan |
|---|---|
| **XGBoost** ⭐ | Gradient boosting — model terbaik |
| Random Forest | Ensemble decision trees |
| Logistic Regression | Baseline linear |
| SVM (RBF kernel) | Support Vector Machine |
| Decision Tree | Single tree |

---

## 🚀 Cara Deploy ke Streamlit Cloud

### 1. Fork / Upload ke GitHub

Upload seluruh isi folder ini ke repository GitHub publik Anda.

```
github.com/<username>/gaming-engagement-app
```

### 2. Buka Streamlit Cloud

Kunjungi [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.

### 3. Deploy

1. Klik **"New app"**
2. Pilih repository Anda
3. Set **Main file path**: `app.py`
4. Klik **"Deploy!"**

Streamlit Cloud akan otomatis membaca `requirements.txt` dan menginstal semua dependensi.

### 4. Selesai 🎉

Aplikasi Anda akan live di URL seperti:
```
https://<username>-gaming-engagement-app.streamlit.app
```

---

## 🖥️ Menjalankan Secara Lokal

```bash
# Clone repo
git clone https://github.com/<username>/gaming-engagement-app.git
cd gaming-engagement-app

# Install dependensi
pip install -r requirements.txt

# Jalankan aplikasi
streamlit run app.py
```

---

## 📊 Halaman Aplikasi

| Halaman | Konten |
|---|---|
| 🏠 Beranda | Overview proyek dan alur kerja |
| 📊 EDA | Distribusi, boxplot, heatmap korelasi, analisis kategorik |
| ⚙️ Data Preparation | Ringkasan preprocessing step-by-step |
| 🤖 Modeling | Perbandingan 5 model dengan chart accuracy |
| 📈 Evaluasi | Classification report, confusion matrix, feature importance, CV |
| 🔮 Prediksi Baru | Form interaktif → prediksi real-time + probabilitas |

---

## 📌 Temuan Utama

- **SessionsPerWeek** dan **AvgSessionDurationMinutes** adalah dua faktor terpenting
- Pemain *High Engagement* bermain lebih sering **dan** lebih lama per sesi
- Model XGBoost mencapai ~**90.9% accuracy** dengan 95% CI [0.9059, 0.9126]

---

## 📄 Lisensi

MIT License — bebas digunakan untuk keperluan akademik dan edukasi.
