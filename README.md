<div align="center">

# 💧 Water Quality Prediction — Deep Learning

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-2.x-red?logo=keras)](https://keras.io)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Dual-task DNN on CPCB Water Quality Monitoring data (India, 2019–2022) — both regression (WQI) and multi-class classification from the same neural network.

**🎓 Part of the [Analytics Vidhya GenAI Pinnacle Plus Program](https://www.analyticsvidhya.com/)**

</div>

---

## 📋 Overview

First deep learning project using TensorFlow/Keras. Tackles two tasks simultaneously on the same dataset — predicting the Water Quality Index (WQI) as a continuous value, and classifying water quality category. Introduces BatchNormalization, Dropout, EarlyStopping, and gradient clipping.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| DL Framework | TensorFlow 2.x / Keras |
| Data | pandas, numpy |
| ML Utils | scikit-learn (imputer, scaler, class weights) |
| Visualization | matplotlib, seaborn |

---

## 📁 Project Structure

```
5th introducing dl/
├── water_quality_dl.ipynb              ← Main notebook
├── WknaT6YxR02YeXYuMDPg_water_quality.csv  ← CPCB dataset
└── README.md
```

---

## 🚀 Setup & Run

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn
jupyter notebook water_quality_dl.ipynb
```

> **GPU optional** — runs on CPU but training is faster with GPU.

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Source | CPCB Water Quality Monitoring, India |
| Period | 2019–2022 |
| Features | 17 (pH, EC, CO3, HCO3, Cl, SO4, NO3, TH, Ca, Mg, Na, K, F, TDS, Year, Lat, Lon) |
| Task 1 | Regression → WQI (continuous) |
| Task 2 | Classification → Quality class (multi-class) |

---

## 🧠 Model Architecture

```
Input (17 features)
    → Dense(256, relu) → BatchNorm → Dropout(0.3)
    → Dense(128, relu) → BatchNorm → Dropout(0.2)
    → Dense(64,  relu) → BatchNorm → Dropout(0.2)
    → Dense(32,  relu)
    → Output (1 for regression / N for classification)
```

| Config | Value |
|--------|-------|
| Loss (regression) | Huber (robust to WQI outliers) |
| Loss (classification) | Sparse Categorical Crossentropy |
| Optimizer | Adam (lr=1e-3, clipnorm=1.0) |
| EarlyStopping | patience=20 |
| ReduceLROnPlateau | factor=0.5, patience=8 |

---

## ⚙️ Key Techniques

- **70/15/15 stratified split** — proper holdout
- **StandardScaler on WQI target** — stable training vs log transform
- **`compute_class_weight('balanced')`** — handles class imbalance
- **gradient clipping** (`clipnorm=1.0`) — prevents explosion on WQI outliers
- **Median imputation** — ~390 missing lat/lon values

---

## 💡 Key Learnings

- BatchNormalization: speeds up training, reduces internal covariate shift
- Dropout: prevents overfitting in dense networks
- EarlyStopping + ReduceLROnPlateau: automatic training control
- Gradient clipping: essential when targets have outliers
- Handling class imbalance in deep learning with class weights
- Why scale the target (WQI) — improves gradient signal

---

## 🎓 Program Context

This project is **Assignment 5** of the **Analytics Vidhya GenAI Pinnacle Plus Program** — introduction to Deep Learning module.

---

## 📄 License

MIT © 2026 [sujitchan431](https://github.com/sujitchan431)
