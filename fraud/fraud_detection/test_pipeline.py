"""test_pipeline.py — verify all modules work correctly"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
print("plotly OK")

from modules.preprocessing import load_preprocessor, get_feature_lists
print("preprocessing OK")

from modules.prediction import (
    prepare_manual_input, predict_single, validate_payment_limit,
    get_transaction_risk_intelligence, PAYMENT_LIMIT_LABELS,
    load_rf_model, load_model_metadata, get_threshold, predict_batch,
    validate_csv_columns, REQUIRED_FEATURES
)
print("prediction OK")

import pickle, json
with open("models/random_forest.pkl", "rb") as f:
    model = pickle.load(f)
prep = load_preprocessor()
meta = load_model_metadata()
threshold = get_threshold(meta)
print(f"Threshold: {threshold}")

# Suspicious transaction (should be FRAUD)
input_df = prepare_manual_input(
    transaction_amount=15000.0, merchant_category="travel", payment_method="credit_card",
    country="UAE", device_type="mobile", transactions_last_24h=7,
    distance_from_home_km=800.0, international_transaction=1,
    failed_attempts=4, account_age_days=60, transaction_hour=2
)
r1 = predict_single(input_df, prep, model, threshold)
print(f"Suspicious: {r1['label']} (fraud_prob={r1['fraud_probability']*100:.1f}%)")
assert r1["predicted_class"] == 1, "ERROR: Suspicious transaction should be FRAUD"

# Normal transaction (should be GENUINE)
input_df2 = prepare_manual_input(
    transaction_amount=200.0, merchant_category="grocery", payment_method="upi",
    country="India", device_type="mobile", transactions_last_24h=1,
    distance_from_home_km=2.0, international_transaction=0,
    failed_attempts=0, account_age_days=1500, transaction_hour=11
)
r2 = predict_single(input_df2, prep, model, threshold)
print(f"Normal: {r2['label']} (fraud_prob={r2['fraud_probability']*100:.1f}%)")
assert r2["predicted_class"] == 0, "ERROR: Normal transaction should be GENUINE"

# Payment limit tests
pv1 = validate_payment_limit(150000.0, "upi")
pv2 = validate_payment_limit(15000.0, "wallet")
pv3 = validate_payment_limit(250000.0, "credit_card")
print(f"UPI 150k: valid={pv1['valid']} (limit {pv1['limit_label']})")
print(f"Wallet 15k: valid={pv2['valid']} (limit {pv2['limit_label']})")
print(f"CC 250k: valid={pv3['valid']} (limit {pv3['limit_label']})")
assert pv1["valid"] == False, "UPI 150k should exceed limit"
assert pv2["valid"] == True, "Wallet 15k should be within limit"
assert pv3["valid"] == True, "CC 250k should be within limit"

# Batch prediction
df = pd.read_csv("data/processed/test_data.csv")
result_df = predict_batch(df.drop("is_fraud", axis=1), prep, model, threshold, meta)
n_fraud_pred = result_df["predicted_class"].sum()
print(f"Batch: {n_fraud_pred} fraud predicted out of {len(result_df)}")

# Check both classes are predicted
assert n_fraud_pred > 0, "ERROR: No fraud detected in batch!"
assert (result_df["predicted_class"] == 0).sum() > 0, "ERROR: No genuine detected!"

# Transaction Risk Intelligence
fi_list = meta.get("feature_importances", [])
feat_names = json.load(open("models/feature_metadata.json")).get("feature_names_out", [])
rti = get_transaction_risk_intelligence(input_df, prep, model, feat_names, fi_list,
                                         r1["fraud_probability"], r1["predicted_class"])
print(f"RTI Risk Level: {rti['risk_level']}")
print(f"RTI Top Feature: {rti['top_features'][0]['feature']}")

print()
print("=" * 50)
print("ALL TESTS PASSED SUCCESSFULLY")
print("=" * 50)
