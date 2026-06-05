# 5th Assignment — Introducing Deep Learning (Water Quality Prediction)

## Project Overview

Deep Learning project on **CPCB Water Quality Monitoring Data (India, 2019–2022)**. Two tasks using TensorFlow/Keras:
1. **Regression** — Predict Water Quality Index (WQI) as continuous value
2. **Classification** — Predict Water Quality Classification (multi-class)

## Tech Stack

| Layer | Technology |
|-------|-----------|
| DL Framework | TensorFlow / Keras |
| Data | pandas, numpy |
| ML Utils | scikit-learn (imputer, scaler, class weights) |
| Visualization | matplotlib, seaborn |
| Format | Jupyter Notebook |

## File Structure

```
5th introducing dl/
├── water_quality_dl.ipynb             ← Main notebook (executed)
├── WknaT6YxR02YeXYuMDPg_water_quality.csv  ← CPCB dataset
└── assignment/                        ← Submitted copy
```

## Dataset

- **Source:** CPCB Water Quality Monitoring (India)
- **Period:** 2019–2022
- **Features (17):** pH, EC, CO3, HCO3, Cl, SO4, NO3, TH, Ca, Mg, Na, K, F, TDS, Year, Latitude, Longitude
- **Targets:** WQI (continuous), Water Quality Classification (multi-class)
- **Issue handled:** ~390 missing Latitude/Longitude → median imputation

## Data Pipeline

```
Load CSV → EDA (WQI dist + class dist + correlation bar) → Median Impute 
→ LabelEncode target → 70/15/15 Stratified Split 
→ StandardScaler (features) → StandardScaler (WQI target) → Class Weights
```

## Task 1 — WQI Regression DNN

**Architecture:** `Dense(256→128→64→32→1)` with BatchNorm + Dropout  
**Loss:** Huber (robust to WQI outliers)  
**Optimizer:** Adam (lr=1e-3, clipnorm=1.0)  
**Callbacks:** EarlyStopping (patience=20) + ReduceLROnPlateau  
**Max epochs:** 300, batch_size=128  
**Metrics:** MAE, R²

## Task 2 — Water Quality Classification DNN

**Architecture:** Similar DNN with softmax output  
**Loss:** Sparse Categorical Crossentropy  
**Class imbalance handled:** `compute_class_weight('balanced')`  
**Metrics:** Accuracy, F1

## Work Completed

- [x] Dual-task DNN (regression + classification in same notebook)
- [x] Proper 70/15/15 stratified train/val/test split
- [x] Feature and target scaling
- [x] Class imbalance handling with balanced weights
- [x] Gradient clipping (clipnorm=1.0) for WQI outlier robustness
- [x] EarlyStopping + ReduceLROnPlateau callbacks
- [x] Training history plots, correlation analysis
- [x] Confusion matrix and classification report

## Complexity

**Medium-High** — First DL project introducing BatchNorm, Dropout, callbacks, gradient clipping, and handling both regression and classification in one notebook.
