"""final_verify.py - Final verification of all features"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 1. Verify model files
files_to_check = [
    "models/random_forest.pkl",
    "models/preprocessor.pkl",
    "models/model_metadata.json",
    "models/feature_metadata.json",
    "data/processed/cleaned_data.csv",
    "data/processed/train_data.csv",
    "data/processed/test_data.csv",
]
print("=== File Status ===")
for f in files_to_check:
    exists = os.path.exists(f)
    status = "OK" if exists else "MISSING"
    print(f"  {status}: {f}")

# 2. Verify model metadata
print()
print("=== Model Metadata ===")
meta = json.load(open("models/model_metadata.json"))
print(f"  Algorithm   : {meta['model_name']}")
print(f"  Threshold   : {meta['threshold']}")
m = meta["metrics"]
print(f"  Accuracy    : {m['accuracy']*100:.2f}%")
print(f"  Precision   : {m['precision_fraud']*100:.2f}%")
print(f"  Recall      : {m['recall_fraud']*100:.2f}%")
print(f"  F1-Score    : {m['f1_fraud']*100:.2f}%")
print(f"  ROC-AUC     : {m['roc_auc']:.4f}")
print(f"  PR-AUC      : {m['pr_auc']:.4f}")
print(f"  TP={meta['tp']} FP={meta['fp']} FN={meta['fn']} TN={meta['tn']}")

# 3. Predictions
import pickle
import numpy as np
import pandas as pd
from modules.prediction import (
    predict_single, prepare_manual_input, load_preprocessor,
    get_threshold, validate_payment_limit, predict_batch
)

with open("models/random_forest.pkl", "rb") as f:
    model = pickle.load(f)
prep = load_preprocessor()
thresh = get_threshold(meta)

# Fraud case
fraud_input = prepare_manual_input(
    transaction_amount=12000.0, merchant_category="travel", payment_method="credit_card",
    country="UAE", device_type="mobile", transactions_last_24h=8,
    distance_from_home_km=1200.0, international_transaction=1,
    failed_attempts=4, account_age_days=45, transaction_hour=3
)
r_fraud = predict_single(fraud_input, prep, model, thresh)

# Genuine case
genuine_input = prepare_manual_input(
    transaction_amount=350.0, merchant_category="grocery", payment_method="upi",
    country="India", device_type="mobile", transactions_last_24h=1,
    distance_from_home_km=3.0, international_transaction=0,
    failed_attempts=0, account_age_days=2000, transaction_hour=10
)
r_genuine = predict_single(genuine_input, prep, model, thresh)

print()
print("=== Prediction Tests ===")
lbl = r_fraud["label"]
prb = r_fraud["fraud_probability"] * 100
rsk = r_fraud["risk_level"]
print(f"  FRAUD case   : {lbl} | Prob={prb:.1f}% | Risk={rsk}")

lbl2 = r_genuine["label"]
prb2 = r_genuine["fraud_probability"] * 100
rsk2 = r_genuine["risk_level"]
print(f"  GENUINE case : {lbl2} | Prob={prb2:.1f}% | Risk={rsk2}")

assert r_fraud["predicted_class"] == 1, "ERROR: Fraud case should return class=1"
assert r_genuine["predicted_class"] == 0, "ERROR: Genuine case should return class=0"
print("  Both predictions correct!")

# 4. Payment limits
print()
print("=== Payment Limit Tests ===")
tests = [
    (150000.0, "upi", False, "UPI 1.5L should exceed limit"),
    (8000.0, "wallet", True, "Wallet 8k should be within limit"),
    (15000.0, "wallet", True, "Wallet 15k should be within limit (limit is 20k)"),
    (250000.0, "credit_card", True, "CC 2.5L should be within limit"),
    (350000.0, "credit_card", False, "CC 3.5L should exceed limit"),
]
all_ok = True
for amt, pm, expected, desc in tests:
    v = validate_payment_limit(amt, pm)
    status = "PASS" if v["valid"] == expected else "FAIL"
    if status == "FAIL":
        all_ok = False
    print(f"  {status}: {desc}")

# 5. Batch prediction
print()
print("=== Batch Prediction Test ===")
test_df = pd.read_csv("data/processed/test_data.csv")
result_df = predict_batch(test_df.drop("is_fraud", axis=1), prep, model, thresh, meta)
n_fraud_pred = int(result_df["predicted_class"].sum())
n_genuine_pred = int((result_df["predicted_class"] == 0).sum())
print(f"  Fraud detected    : {n_fraud_pred}")
print(f"  Genuine detected  : {n_genuine_pred}")
assert n_fraud_pred > 0, "ERROR: No fraud detected in batch!"
assert n_genuine_pred > 0, "ERROR: No genuine detected in batch!"
print("  Batch prediction working correctly!")

# 6. Feature importances
print()
print("=== Top 5 Feature Importances ===")
fi = meta.get("feature_importances", [])[:5]
for item in fi:
    fname = item["feature"][:35]
    imp = item["importance"] * 100
    print(f"  {fname:35s}: {imp:.2f}%")

print()
print("=" * 50)
if all_ok:
    print("ALL VERIFICATION TESTS PASSED")
else:
    print("SOME TESTS FAILED - CHECK ABOVE")
print("=" * 50)
