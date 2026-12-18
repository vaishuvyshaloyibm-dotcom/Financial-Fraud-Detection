"""
modules/preprocessing.py
=========================
Preprocessing Module – Financial Fraud Detection (Random Forest Only)

Handles:
1. Feature group definitions (numerical / categorical / target)
2. Stratified train-test split (80:20)
3. ColumnTransformer pipeline: StandardScaler + OneHotEncoder
4. Fit on training data ONLY (no data leakage)
5. Save preprocessor + feature metadata to models/

Note   : Dataset is synthetic.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ──────────────────────────────────────────────────────────────────────────────
# Default paths
# ──────────────────────────────────────────────────────────────────────────────
_BASE = os.path.join(os.path.dirname(__file__), "..")
CLEANED_DATA_PATH  = os.path.join(_BASE, "data", "processed", "cleaned_data.csv")
PREPROCESSOR_PATH  = os.path.join(_BASE, "models", "preprocessor.pkl")
TRAIN_DATA_PATH    = os.path.join(_BASE, "data", "processed", "train_data.csv")
TEST_DATA_PATH     = os.path.join(_BASE, "data", "processed", "test_data.csv")
FEATURE_META_PATH  = os.path.join(_BASE, "models", "feature_metadata.json")

# ──────────────────────────────────────────────────────────────────────────────
# Feature definitions (must match data_cleaning.py output)
# ──────────────────────────────────────────────────────────────────────────────
NUMERICAL_FEATURES_CORE = [
    "transaction_amount",
    "transactions_last_24h",
    "distance_from_home_km",
    "international_transaction",
    "failed_attempts",
    "account_age_days",
    "transaction_hour",
]
TEMPORAL_FEATURES   = ["transaction_weekday", "transaction_month"]
CATEGORICAL_FEATURES = ["merchant_category", "payment_method", "country", "device_type"]
TARGET              = "is_fraud"
EXCLUDE_COLS        = ["transaction_id", "transaction_datetime"]


def get_feature_lists(df: pd.DataFrame) -> tuple:
    """Return actual numerical and categorical feature lists present in df."""
    numerical   = [c for c in NUMERICAL_FEATURES_CORE + TEMPORAL_FEATURES if c in df.columns]
    categorical = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    return numerical, categorical


def split_data(df: pd.DataFrame, test_size: float = 0.20,
               random_state: int = 42) -> tuple:
    """Stratified train-test split preserving fraud class ratio."""
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS + [TARGET]]
    X = df[feature_cols]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    print(f"[PREPROCESSING] Train: {len(X_train):,} rows  fraud={y_train.mean()*100:.2f}%")
    print(f"[PREPROCESSING] Test : {len(X_test):,} rows  fraud={y_test.mean()*100:.2f}%")
    return X_train, X_test, y_train, y_test


def build_preprocessor(numerical_features: list,
                       categorical_features: list) -> ColumnTransformer:
    """Build unfitted ColumnTransformer (StandardScaler + OneHotEncoder)."""
    num_pipeline = Pipeline([("scaler", StandardScaler())])
    cat_pipeline = Pipeline([
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numerical_features),
            ("cat", cat_pipeline, categorical_features),
        ],
        remainder="drop"
    )


def get_feature_names(preprocessor: ColumnTransformer,
                      numerical_features: list,
                      categorical_features: list) -> list:
    """Return output feature names from a fitted ColumnTransformer."""
    ohe_features = list(
        preprocessor.named_transformers_["cat"]
        .named_steps["ohe"]
        .get_feature_names_out(categorical_features)
    )
    return numerical_features + ohe_features


def save_preprocessor(preprocessor, path: str = PREPROCESSOR_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(preprocessor, f)
    print(f"[PREPROCESSING] Preprocessor saved -> {path}")


def load_preprocessor(path: str = PREPROCESSOR_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_feature_metadata(numerical_features: list, categorical_features: list,
                           feature_names_out: list,
                           df_train_raw: pd.DataFrame,
                           path: str = FEATURE_META_PATH) -> None:
    """Save feature lists and training data statistics for prediction-time use."""
    # Compute training range per numerical feature
    ranges = {}
    for col in numerical_features:
        ranges[col] = {
            "min": float(df_train_raw[col].min()),
            "max": float(df_train_raw[col].max()),
            "mean": float(df_train_raw[col].mean()),
            "std": float(df_train_raw[col].std()),
        }
    # Unique categories per categorical feature
    categories = {}
    for col in categorical_features:
        categories[col] = sorted(df_train_raw[col].dropna().unique().tolist())

    meta = {
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "feature_names_out": feature_names_out,
        "training_ranges": ranges,
        "training_categories": categories,
        "n_features_out": len(feature_names_out),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[PREPROCESSING] Feature metadata saved -> {path}")


def save_train_test(X_train, X_test, y_train, y_test,
                    train_path=TRAIN_DATA_PATH,
                    test_path=TEST_DATA_PATH) -> None:
    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    train_df = X_train.copy(); train_df[TARGET] = y_train.values
    test_df  = X_test.copy();  test_df[TARGET]  = y_test.values
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"[PREPROCESSING] Train/test CSVs saved.")


def run_preprocessing_pipeline(cleaned_path=CLEANED_DATA_PATH,
                                preprocessor_path=PREPROCESSOR_PATH) -> dict:
    """Run complete preprocessing pipeline. Returns result dict."""
    print("\n" + "="*68)
    print("  PREPROCESSING PIPELINE — Financial Fraud Detection")
    print("="*68)

    df = pd.read_csv(cleaned_path)
    print(f"[PREPROCESSING] Loaded {len(df):,} rows.")

    numerical_features, categorical_features = get_feature_lists(df)
    print(f"[PREPROCESSING] Numerical  : {numerical_features}")
    print(f"[PREPROCESSING] Categorical: {categorical_features}")

    X_train_raw, X_test_raw, y_train, y_test = split_data(df)
    preprocessor = build_preprocessor(numerical_features, categorical_features)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test  = preprocessor.transform(X_test_raw)
    feature_names_out = get_feature_names(preprocessor, numerical_features, categorical_features)

    print(f"[PREPROCESSING] Output dimensions: {X_train.shape[1]} features")

    save_preprocessor(preprocessor, preprocessor_path)
    save_train_test(X_train_raw, X_test_raw, y_train, y_test)
    save_feature_metadata(numerical_features, categorical_features,
                          feature_names_out, X_train_raw)

    print("[PREPROCESSING] Done Done.\n")
    return {
        "X_train_raw": X_train_raw,
        "X_test_raw":  X_test_raw,
        "y_train":     y_train,
        "y_test":      y_test,
        "X_train":     X_train,
        "X_test":      X_test,
        "preprocessor":        preprocessor,
        "numerical_features":  numerical_features,
        "categorical_features": categorical_features,
        "feature_names_out":   feature_names_out,
    }


if __name__ == "__main__":
    r = run_preprocessing_pipeline()
    print(f"X_train: {r['X_train'].shape}, X_test: {r['X_test'].shape}")
