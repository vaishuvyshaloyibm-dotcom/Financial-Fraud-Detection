"""
modules/prediction.py
======================
Prediction Module – Financial Fraud Detection (Random Forest Only)

Provides:
1. Single manual transaction prediction
2. Multiple transaction entry prediction
3. CSV batch prediction
4. Payment-method-specific transaction limit validation
5. Transaction Risk Intelligence (feature-level explanation)

Threshold is loaded from models/model_metadata.json (computed during training).
If not found, falls back to 0.30.

Note   : Dataset is synthetic.
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Default paths
# ──────────────────────────────────────────────────────────────────────────────
_BASE             = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR        = os.path.join(_BASE, "models")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")
MODEL_PATH        = os.path.join(MODELS_DIR, "random_forest.pkl")
META_PATH         = os.path.join(MODELS_DIR, "model_metadata.json")
FEATURE_META_PATH = os.path.join(MODELS_DIR, "feature_metadata.json")

# ──────────────────────────────────────────────────────────────────────────────
# Payment method transaction limits (INR) — configurable demonstration limits
# These are application-level limits for demonstration. Not universal regulations.
# ──────────────────────────────────────────────────────────────────────────────
PAYMENT_LIMITS_INR = {
    "credit_card": 1_000_000,  # ₹10,00,000
    "debit_card":  1_000_000,  # ₹10,00,000
    "wallet":         10_000,  # ₹10,000
    "upi":           100_000,  # ₹1,00,000
    "net_banking":   100_000,  # ₹1,00,000
}

PAYMENT_LIMIT_LABELS = {
    "credit_card": "₹10,00,000",
    "debit_card":  "₹10,00,000",
    "wallet":      "₹10,000",
    "upi":         "₹1,00,000",
    "net_banking": "₹1,00,000",
}

# ──────────────────────────────────────────────────────────────────────────────
# Required feature columns
# ──────────────────────────────────────────────────────────────────────────────
REQUIRED_FEATURES = [
    "transaction_amount",
    "merchant_category",
    "payment_method",
    "country",
    "device_type",
    "transactions_last_24h",
    "distance_from_home_km",
    "international_transaction",
    "failed_attempts",
    "account_age_days",
    "transaction_hour",
]
OPTIONAL_FEATURES   = ["transaction_weekday", "transaction_month"]
CATEGORICAL_COLS    = ["merchant_category", "payment_method", "country", "device_type"]
NUMERICAL_COLS      = [
    "transaction_amount", "transactions_last_24h", "distance_from_home_km",
    "international_transaction", "failed_attempts", "account_age_days", "transaction_hour"
]

# ──────────────────────────────────────────────────────────────────────────────
# Loader helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_preprocessor(path: str = PREPROCESSOR_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_rf_model(path: str = MODEL_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_model_metadata(path: str = META_PATH) -> dict:
    """Load model metadata including optimal threshold."""
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def load_feature_metadata(path: str = FEATURE_META_PATH) -> dict:
    """Load feature metadata including training ranges and categories."""
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def get_threshold(meta: dict = None) -> float:
    """Return the optimal classification threshold."""
    if meta is None:
        meta = load_model_metadata()
    return float(meta.get("threshold", 0.30))


# ──────────────────────────────────────────────────────────────────────────────
# Payment limit validation
# ──────────────────────────────────────────────────────────────────────────────

def validate_payment_limit(amount: float, payment_method: str) -> dict:
    """
    Validate a transaction amount against the payment-method-specific limit.

    This is a separate check from fraud prediction.
    Exceeding a limit does NOT make a transaction fraudulent.

    Parameters
    ----------
    amount         : transaction amount in INR
    payment_method : one of the PAYMENT_LIMITS_INR keys

    Returns
    -------
    dict:
        valid        : bool
        limit        : int (limit in INR)
        limit_label  : str (formatted limit)
        message      : str
        payment_method : str
    """
    pm_key = payment_method.strip().lower()
    limit  = PAYMENT_LIMITS_INR.get(pm_key, None)

    if limit is None:
        return {
            "valid":          True,
            "limit":          None,
            "limit_label":    "No limit configured",
            "message":        f"No configured limit for payment method: {payment_method}",
            "payment_method": payment_method,
        }

    label   = PAYMENT_LIMIT_LABELS.get(pm_key, f"₹{limit:,}")
    valid   = amount <= limit
    message = (
        f"✅ Amount ₹{amount:,.2f} is within the {payment_method.upper()} limit of {label}."
        if valid else
        f"⚠️ Amount ₹{amount:,.2f} exceeds the {payment_method.upper()} limit of {label}."
    )

    return {
        "valid":          valid,
        "limit":          limit,
        "limit_label":    label,
        "message":        message,
        "payment_method": payment_method,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Input preparation
# ──────────────────────────────────────────────────────────────────────────────

def prepare_manual_input(
    transaction_amount: float,
    merchant_category: str,
    payment_method: str,
    country: str,
    device_type: str,
    transactions_last_24h: int,
    distance_from_home_km: float,
    international_transaction: int,
    failed_attempts: int,
    account_age_days: int,
    transaction_hour: int,
    transaction_weekday: int = None,
    transaction_month: int = None,
) -> pd.DataFrame:
    """
    Convert manual user inputs into a single-row DataFrame for the preprocessor.
    Categorical strings are lowercased to match training data format.
    """
    row = {
        "transaction_amount":        float(transaction_amount),
        "merchant_category":         str(merchant_category).strip().lower(),
        "payment_method":            str(payment_method).strip().lower(),
        "country":                   str(country).strip(),
        "device_type":               str(device_type).strip().lower(),
        "transactions_last_24h":     int(transactions_last_24h),
        "distance_from_home_km":     float(distance_from_home_km),
        "international_transaction": int(international_transaction),
        "failed_attempts":           int(failed_attempts),
        "account_age_days":          int(account_age_days),
        "transaction_hour":          int(transaction_hour),
        "transaction_weekday":       int(transaction_weekday) if transaction_weekday is not None else 2,
        "transaction_month":         int(transaction_month) if transaction_month is not None else 6,
    }
    return pd.DataFrame([row])


def validate_csv_columns(df: pd.DataFrame) -> tuple:
    """Check CSV contains all required feature columns."""
    missing = [col for col in REQUIRED_FEATURES if col not in df.columns]
    return (len(missing) == 0), missing


def preprocess_csv_input(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalise a user-uploaded CSV for prediction."""
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()
    for col in NUMERICAL_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df[NUMERICAL_COLS] = df[NUMERICAL_COLS].fillna(0)
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("unknown")
    if "transaction_weekday" not in df.columns:
        df["transaction_weekday"] = 2
    if "transaction_month" not in df.columns:
        df["transaction_month"] = 6
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Transaction Risk Intelligence
# ──────────────────────────────────────────────────────────────────────────────

def get_transaction_risk_intelligence(input_df: pd.DataFrame,
                                       preprocessor,
                                       model,
                                       feature_names_out: list,
                                       feature_importances: list,
                                       fraud_probability: float,
                                       predicted_class: int) -> dict:
    """
    Generate Transaction Risk Intelligence: explains which features contributed
    most to the prediction for this specific transaction.

    Uses model-level feature importances (Random Forest) combined with the
    transaction's feature values to highlight the most risk-relevant features.

    Returns
    -------
    dict:
        top_features : list of dicts with feature, value, importance, risk_flag
        risk_summary : str
    """
    # Map feature importances
    fi_dict = {item["feature"]: item["importance"] for item in feature_importances}

    # Get raw input values for display
    input_row = input_df.iloc[0]

    # Key risk indicators and their display names
    risk_features = {
        "transaction_amount":        ("Transaction Amount (₹)", input_row.get("transaction_amount", 0)),
        "international_transaction": ("International Transaction", input_row.get("international_transaction", 0)),
        "failed_attempts":           ("Failed Attempts", input_row.get("failed_attempts", 0)),
        "distance_from_home_km":     ("Distance from Home (km)", input_row.get("distance_from_home_km", 0)),
        "transactions_last_24h":     ("Transactions in Last 24h", input_row.get("transactions_last_24h", 0)),
        "transaction_hour":          ("Transaction Hour", input_row.get("transaction_hour", 0)),
        "account_age_days":          ("Account Age (days)", input_row.get("account_age_days", 0)),
    }

    top_features = []
    for feat_key, (display_name, value) in risk_features.items():
        # Find importance from OHE feature names or direct name
        importance = fi_dict.get(feat_key, 0.0)
        # Also check if this feature name appears as a prefix in feature_names_out
        if importance == 0.0:
            matching = [fi_dict[k] for k in fi_dict if k.startswith(feat_key)]
            if matching:
                importance = max(matching)

        top_features.append({
            "feature":    display_name,
            "raw_key":    feat_key,
            "value":      value,
            "importance": round(importance * 100, 2),  # as percentage
        })

    # Sort by importance descending
    top_features.sort(key=lambda x: x["importance"], reverse=True)

    # Risk level
    if fraud_probability >= 0.70:
        risk_level = "HIGH"
        risk_color = "red"
    elif fraud_probability >= 0.35:
        risk_level = "MEDIUM"
        risk_color = "orange"
    else:
        risk_level = "LOW"
        risk_color = "green"

    risk_summary = (
        f"This transaction was predicted as {'FRAUD' if predicted_class == 1 else 'GENUINE'} "
        f"with a fraud probability of {fraud_probability*100:.1f}% (Risk: {risk_level}). "
        f"The most influential factor was '{top_features[0]['feature']}' "
        f"(importance: {top_features[0]['importance']:.1f}%). "
        f"Note: Feature importance reflects model-level patterns, not direct causation."
    )

    return {
        "top_features":    top_features[:7],
        "risk_level":      risk_level,
        "risk_color":      risk_color,
        "risk_summary":    risk_summary,
        "fraud_probability": fraud_probability,
        "genuine_probability": 1.0 - fraud_probability,
        "predicted_class": predicted_class,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Core prediction functions
# ──────────────────────────────────────────────────────────────────────────────

def predict_single(input_df: pd.DataFrame,
                   preprocessor,
                   model,
                   threshold: float = None,
                   meta: dict = None) -> dict:
    """
    Predict fraud class and probability for a single-row DataFrame.

    Uses the optimal threshold from model metadata (not the default 0.5).
    This is critical for detecting fraud in an imbalanced dataset.

    Returns
    -------
    dict:
        predicted_class      : int (0 = Genuine, 1 = Fraud)
        fraud_probability    : float
        genuine_probability  : float
        label                : str
        risk_level           : str
        threshold            : float used
    """
    if threshold is None:
        threshold = get_threshold(meta)

    X = preprocessor.transform(input_df)
    proba_fraud   = float(model.predict_proba(X)[0][1])
    proba_genuine = 1.0 - proba_fraud
    pred          = int(proba_fraud >= threshold)
    label         = "Fraudulent" if pred == 1 else "Genuine"

    if proba_fraud >= 0.70:
        risk = "HIGH"
    elif proba_fraud >= 0.35:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "predicted_class":    pred,
        "fraud_probability":  round(proba_fraud, 6),
        "genuine_probability": round(proba_genuine, 6),
        "label":              label,
        "risk_level":         risk,
        "threshold":          threshold,
    }


def predict_batch(df: pd.DataFrame,
                  preprocessor,
                  model,
                  threshold: float = None,
                  meta: dict = None,
                  model_name: str = "Random Forest") -> pd.DataFrame:
    """
    Predict fraud class and probability for every row in a DataFrame.

    Returns DataFrame with original columns plus prediction columns.
    Also adds payment_limit_valid column for each row.
    """
    if threshold is None:
        threshold = get_threshold(meta)

    df_clean  = preprocess_csv_input(df)
    X         = preprocessor.transform(df_clean)
    probas    = model.predict_proba(X)[:, 1]
    preds     = (probas >= threshold).astype(int)

    result_df = df.copy().reset_index(drop=True)
    result_df["fraud_probability"]  = np.round(probas, 6)
    result_df["genuine_probability"] = np.round(1 - probas, 6)
    result_df["predicted_class"]    = preds.astype(int)
    result_df["label"]              = ["Fraudulent" if p == 1 else "Genuine" for p in preds]
    result_df["threshold_used"]     = threshold
    result_df["model_used"]         = model_name

    # Payment limit validation per row
    if "payment_method" in df_clean.columns and "transaction_amount" in df_clean.columns:
        limit_valid = []
        for _, row in df_clean.iterrows():
            val = validate_payment_limit(
                float(row.get("transaction_amount", 0)),
                str(row.get("payment_method", ""))
            )
            limit_valid.append(val["valid"])
        result_df["payment_limit_valid"] = limit_valid

    n_fraud = int((preds == 1).sum())
    n_total = len(preds)
    print(f"[PREDICTION] Batch: {n_total} transactions -> {n_fraud} flagged as fraud "
          f"({n_fraud/n_total*100:.2f}%)  threshold={threshold:.4f}")
    return result_df


# ──────────────────────────────────────────────────────────────────────────────
# High-level convenience functions
# ──────────────────────────────────────────────────────────────────────────────

def predict_from_manual(**kwargs) -> dict:
    """
    Load saved artefacts and predict from manual keyword arguments.
    kwargs must include all REQUIRED_FEATURES.
    """
    preprocessor = load_preprocessor()
    model        = load_rf_model()
    meta         = load_model_metadata()
    threshold    = get_threshold(meta)
    input_df     = prepare_manual_input(**kwargs)
    result       = predict_single(input_df, preprocessor, model, threshold)
    result["model_used"] = "Random Forest"
    return result


def predict_from_csv(csv_path: str) -> pd.DataFrame:
    """Load saved artefacts and predict all rows in a CSV file."""
    df = pd.read_csv(csv_path)
    is_valid, missing = validate_csv_columns(df)
    if not is_valid:
        raise ValueError(f"CSV is missing required columns: {missing}")

    preprocessor = load_preprocessor()
    model        = load_rf_model()
    meta         = load_model_metadata()
    threshold    = get_threshold(meta)
    return predict_batch(df, preprocessor, model, threshold, meta)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Test manual prediction — typical high-risk transaction
    r = predict_from_manual(
        transaction_amount=4500.0,
        merchant_category="travel",
        payment_method="credit_card",
        country="UAE",
        device_type="mobile",
        transactions_last_24h=8,
        distance_from_home_km=250.0,
        international_transaction=1,
        failed_attempts=3,
        account_age_days=90,
        transaction_hour=2,
    )
    print(f"Label          : {r['label']}")
    print(f"Fraud Prob     : {r['fraud_probability']*100:.2f}%")
    print(f"Genuine Prob   : {r['genuine_probability']*100:.2f}%")
    print(f"Risk Level     : {r['risk_level']}")
    print(f"Threshold Used : {r['threshold']:.4f}")

    # Test payment limit
    for pm in ["upi", "wallet", "credit_card"]:
        v = validate_payment_limit(150000.0, pm)
        print(f"{pm:15s}: {v['message']}")
