# Financial Fraud Detection — Project Plan

## Project Overview
This is a Machine Learning project that detects financial fraud using a synthetic dataset of 9,000 transaction records. The project covers the full data science pipeline: cleaning, EDA, statistical testing, model training, evaluation, and an interactive Streamlit dashboard.

---

## Dataset
- **File:** `financial_fraud_detection_9000_synthetic.csv`
- **Records:** 9,000 transactions
- **Target Variable:** `is_fraud` (0 = Genuine, 1 = Fraudulent)
- **Note:** This is a **synthetic** dataset. Performance metrics do not represent real-world financial fraud detection capabilities.

### Columns
| Column | Type | Role |
|---|---|---|
| transaction_id | string | Identifier (excluded from training) |
| transaction_datetime | datetime | Feature (extract weekday, month) |
| transaction_amount | float | Numerical feature |
| merchant_category | string | Categorical feature |
| payment_method | string | Categorical feature |
| country | string | Categorical feature |
| device_type | string | Categorical feature |
| transactions_last_24h | int | Numerical feature |
| distance_from_home_km | float | Numerical feature |
| international_transaction | int | Numerical feature (binary) |
| failed_attempts | int | Numerical feature |
| account_age_days | int | Numerical feature |
| transaction_hour | int | Numerical feature |
| is_fraud | int | Target (0/1) |

---

## Development Phases

### Phase 1: Data Cleaning [ COMPLETE ]
- Load raw CSV
- Check for missing values, duplicates, data type issues
- Validate transaction_datetime vs transaction_hour consistency
- Extract weekday and month from transaction_datetime
- Save cleaned dataset to `data/processed/cleaned_data.csv`

### Phase 2: EDA [ COMPLETE ]
- Distribution plots for numerical features
- Class distribution (fraud vs genuine)
- Categorical feature breakdowns by fraud label
- Correlation heatmap
- Save all figures to `reports/figures/`

### Phase 3: Statistical Analysis [ COMPLETE ]
- Descriptive statistics (mean, median, std, min, max)
- Normality tests (Shapiro-Wilk on sample)
- Mann-Whitney U test for numerical features
- Welch's t-test where assumptions satisfied
- Chi-square test for categorical features
- Pearson and Spearman correlations
- Bonferroni multiple-testing correction
- Effect size (Cohen's d / rank-biserial correlation)
- Save report to `reports/statistical_analysis_report.txt`

### Phase 4: Preprocessing [ COMPLETE ]
- Stratified 80:20 train-test split
- ColumnTransformer: StandardScaler (numerical) + OneHotEncoder (categorical)
- Avoid target leakage
- Save preprocessor to `models/preprocessor.pkl`

### Phase 5: Model Training [ COMPLETE ]
- Logistic Regression (class_weight='balanced')
- Decision Tree (class_weight='balanced')
- Random Forest (class_weight='balanced')
- Gradient Boosting
- SMOTENC applied to training data only
- Save all models to `models/`

### Phase 6: Model Evaluation [ COMPLETE ]
- Precision, Recall, F1-score per class
- ROC-AUC
- PR-AUC / Average Precision
- Confusion Matrix
- Save evaluation report to `reports/model_evaluation_report.txt`

### Phase 7: Prediction Module [ COMPLETE ]
- Accept manual input or CSV upload
- Validate CSV columns
- Load saved pipeline (preprocessor + model)
- Display predicted class, fraud probability, summary
- Downloadable prediction CSV

### Phase 8: Streamlit Dashboard [ COMPLETE ]
- Multi-page app: Overview, EDA, Statistics, Models, Predict
- Fully interactive
- Professional layout

---

## File Structure
```
fraud_detection/
├── data/
│   ├── raw/                        # Original dataset (read-only)
│   └── processed/                  # Cleaned and split datasets
├── models/                         # Saved models and preprocessor
├── modules/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── statistical_analysis.py
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── prediction.py
├── reports/
│   └── figures/                    # All EDA and evaluation plots
├── pages/                          # Streamlit multi-page tabs
│   ├── 1_EDA.py
│   ├── 2_Statistics.py
│   ├── 3_Models.py
│   └── 4_Predict.py
├── app.py                          # Main Streamlit app
├── run_pipeline.py                 # End-to-end training pipeline
├── requirements.txt
├── README.md
└── plan.md
```

---

## Status Tracking
- [x] Plan created
- [x] Data cleaning module
- [x] EDA module
- [x] Statistical analysis module
- [x] Preprocessing module
- [x] Model training module
- [x] Model evaluation module
- [x] Prediction module
- [x] Streamlit dashboard
- [x] requirements.txt
- [x] README.md
- [x] End-to-end pipeline tested
