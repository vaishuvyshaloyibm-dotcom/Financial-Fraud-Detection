# Financial Fraud Detection Using Data Analytics and Machine Learning

> **Dataset:** Synthetic — 9,000 transaction records  
> ⚠️ This dataset is **artificially generated**. Results do not reflect real-world financial fraud detection performance.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Dataset Description](#dataset-description)
- [Quick Start](#quick-start)
- [Module Descriptions](#module-descriptions)
- [Running the Dashboard](#running-the-dashboard)
- [Important Notes](#important-notes)

---

## Project Overview

This project demonstrates a **complete end-to-end machine learning pipeline** for financial fraud detection, covering:

| Stage | Description |
|---|---|
| Data Cleaning | Missing value handling, type correction, datetime feature extraction |
| EDA | 9+ visualisations: distributions, correlations, categorical breakdowns |
| Statistical Analysis | Descriptive statistics, Welch independent-samples T-test, Pearson Chi-square test |
| Preprocessing | ColumnTransformer: StandardScaler + OneHotEncoder, stratified 80:20 split |
| Model Training | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting |
| Evaluation | F1-score, ROC-AUC, PR-AUC, Confusion Matrix |
| Prediction | Manual input or CSV upload via Streamlit dashboard |

---

## Project Structure

```
fraud_detection/
├── data/
│   ├── raw/                       ← Original dataset (read-only)
│   │   └── financial_fraud_detection_9000_synthetic.csv
│   └── processed/                 ← Cleaned and split datasets
│       ├── cleaned_data.csv
│       ├── train_data.csv
│       └── test_data.csv
│
├── models/                        ← Saved model artefacts (.pkl)
│   ├── preprocessor.pkl
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   └── best_model_name.txt
│
├── modules/                       ← Python source modules
│   ├── __init__.py
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── statistical_analysis.py
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── prediction.py
│
├── reports/
│   ├── figures/                   ← All EDA and evaluation PNG plots
│   ├── statistical_analysis_report.txt
│   └── model_evaluation_report.txt
│
├── app.py                         ← Streamlit multi-page dashboard
├── run_pipeline.py                ← End-to-end pipeline runner
├── requirements.txt
├── README.md
└── plan.md
```

---

## Dataset Description

**File:** `financial_fraud_detection_9000_synthetic.csv`  
**Records:** 9,000 transactions  
**Target:** `is_fraud` (0 = Genuine, 1 = Fraudulent)

| Column | Type | Description |
|---|---|---|
| transaction_id | string | Unique transaction identifier (excluded from training) |
| transaction_datetime | datetime | Date and time of the transaction |
| transaction_amount | float | Amount in currency units |
| merchant_category | string | Category of merchant (grocery, fuel, travel, …) |
| payment_method | string | Method used (credit_card, upi, net_banking, …) |
| country | string | Country where the transaction occurred |
| device_type | string | Device used (mobile, desktop, tablet) |
| transactions_last_24h | int | Number of transactions by this account in the last 24 hours |
| distance_from_home_km | float | Distance from the account holder's home address (km) |
| international_transaction | int | 1 if the transaction is international, 0 otherwise |
| failed_attempts | int | Number of failed login/transaction attempts before this transaction |
| account_age_days | int | Age of the account in days |
| transaction_hour | int | Hour of day (0–23) when the transaction occurred |
| is_fraud | int | **Target:** 0 = Genuine, 1 = Fraudulent |

**Derived features** (added during cleaning):
- `transaction_weekday` — day of week (0=Mon … 6=Sun)
- `transaction_month` — month (1=Jan … 12=Dec)

---

## Quick Start

### 1. Prerequisites

Python 3.9+ is required.

```bash
# From the fraud_detection/ directory
pip install -r requirements.txt
```

### 2. Place the Dataset

Place the original CSV at:
```
c:\3rd BCA\excel\financial_fraud_detection_9000_synthetic.csv
```
*(The pipeline will copy it automatically to `data/raw/`)*

### 3. Run the Full Pipeline

```bash
# From the fraud_detection/ directory
python run_pipeline.py
```

This will:
- Clean the data
- Generate all EDA figures
- Perform statistical analysis
- Train and evaluate all 4 models
- Save all artefacts

**With SMOTENC** (optional oversampling):
```bash
python run_pipeline.py --smotenc
```

### 4. Launch the Dashboard

```bash
streamlit run app.py
```

Then open your browser at: `http://localhost:8501`

---

## Module Descriptions

### `modules/data_cleaning.py`
- Loads raw CSV, checks for missing values and duplicates
- Parses `transaction_datetime` and extracts `transaction_weekday` and `transaction_month`
- Checks consistency between `transaction_datetime` hour and `transaction_hour`
- Saves `data/processed/cleaned_data.csv`

### `modules/eda.py`
- Generates 9 visualisation types: class distribution, distributions by class, box plots,
  categorical breakdowns, fraud rate charts, correlation heatmap, scatter plots, time patterns
- Saves PNG files to `reports/figures/`

### `modules/statistical_analysis.py`
- Descriptive statistics: count, mean, median, mode, standard deviation, variance, quartiles, skewness and kurtosis
- Welch independent-samples T-test comparing genuine and fraud-labelled numerical features
- Standard Pearson Chi-square test of independence for categorical features
- Each test reports its hypotheses, statistic, p-value, significance decision and expected-frequency check where applicable
- Saves result tables as CSV and the report to `reports/statistical_analysis_report.txt`
- The dashboard includes a chart for the selected T-test feature and categorical contingency chart

### `modules/preprocessing.py`
- Stratified 80:20 train-test split (preserves fraud ratio)
- ColumnTransformer: `StandardScaler` for numerical, `OneHotEncoder` for categorical
- Fitted only on training data to prevent data leakage
- Saves `models/preprocessor.pkl`

### `modules/model_training.py`
- Logistic Regression with `class_weight='balanced'`
- Decision Tree with `class_weight='balanced'`
- Random Forest with `class_weight='balanced'`
- Gradient Boosting with inverse-frequency sample weights
- Optional SMOTENC for synthetic minority oversampling (training data only)
- Saves model `.pkl` files to `models/`

### `modules/model_evaluation.py`
- Evaluates all models on the held-out test set
- Metrics: Precision, Recall, F1 (fraud class), ROC-AUC, PR-AUC, Confusion Matrix
- Plots: confusion matrices, ROC curves, PR curves, metrics comparison, feature importances
- Saves `reports/model_evaluation_report.txt` and 5 figures

### Payment-method transaction limits (project configuration)

| Payment method | Configured limit |
|---|---:|
| Credit card | ₹10,00,000 |
| Debit card | ₹10,00,000 |
| Wallet | ₹10,000 |
| UPI | ₹1,00,000 |
| Net banking | ₹1,00,000 |

Exceeding a configured limit displays a high-value warning; it does not by itself mark a transaction as fraud. The Random Forest prediction remains separate. These are project demonstration settings, not universal bank or regulatory limits.

### `modules/prediction.py`
- Manual input: accepts 11 transaction fields, returns predicted class + probability + summary
- Batch CSV: validates required columns, runs batch inference, returns downloadable results
- Loads the saved preprocessor and model — exact same pipeline used in training

---

## Running the Dashboard

The Streamlit dashboard has 5 sections:

| Page | Contents |
|---|---|
| 🏠 Home | Dataset summary, pipeline status, data preview |
| 📊 EDA | All EDA figures with explanations |
| 📐 Statistics | Interactive statistical test results with significance highlighting |
| 🤖 Models | Confusion matrices, ROC/PR curves, feature importances, downloadable report |
| 🔮 Predict | Manual form + CSV upload with downloadable prediction output |

```bash
streamlit run app.py
```

---

## Important Notes

1. **Synthetic data disclaimer:** The dataset is artificially generated. Fraud patterns are simulated and do not represent real financial transactions. Model performance on this dataset cannot be used to claim real-world fraud detection capability.

2. **Class imbalance:** The dataset is intentionally imbalanced. Do not judge models by accuracy. Use F1-score, ROC-AUC, and PR-AUC.

3. **No data leakage:** The preprocessor is fitted only on training data. SMOTENC (if used) is applied only to training data. The test set is never touched during training or resampling.

4. **Reproducibility:** All random seeds are set to `42`.

---

## Technologies Used

| Library | Purpose |
|---|---|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Preprocessing, models, metrics |
| `scipy` | Statistical tests |
| `matplotlib` / `seaborn` | Visualisation |
| `imbalanced-learn` | SMOTENC resampling |
| `streamlit` | Interactive dashboard |

---

*Financial Fraud Detection*


Model scope: This project uses only Random Forest Classifier. The evaluation report is generated from the saved held-out test metadata. The Statistical Analysis dashboard has two dropdowns: first select a dataset column (such as Transaction Amount, Account Age, Payment Method, or Transaction Date & Time), then select a measure (such as mean, median, mode, skewness, or kurtosis where applicable). One chart is displayed for the selected column and measure.
