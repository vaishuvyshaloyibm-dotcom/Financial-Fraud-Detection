"""
train_model.py
==============
Standalone training script for the Financial Fraud Detection System.

Runs the complete pipeline:
  1. Data cleaning
  2. Preprocessing (stratified split + ColumnTransformer)
  3. Random Forest training with hyperparameter tuning
  4. Optimal threshold determination
  5. Model evaluation on held-out test set
  6. Saving all artefacts to models/

Usage:
  python train_model.py              # with hyperparameter tuning (recommended)
  python train_model.py --no-tune    # skip tuning, use default parameters (faster)

Note   : Dataset is synthetic.
"""

import os
import sys
import argparse

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.data_cleaning   import run_cleaning_pipeline
from modules.preprocessing   import run_preprocessing_pipeline
from modules.model_training  import run_training_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Train the Random Forest Fraud Detection model."
    )
    parser.add_argument(
        "--no-tune", action="store_true",
        help="Skip hyperparameter tuning (faster, uses default parameters)"
    )
    args = parser.parse_args()
    tune = not args.no_tune

    print("\n" + "="*68)
    print("  FINANCIAL FRAUD DETECTION — Full Training Pipeline")
    print("="*68)

    # Step 1: Data cleaning
    print("\n[STEP 1/3] Data Cleaning...")
    cleaned_df = run_cleaning_pipeline()

    # Step 2: Preprocessing
    print("\n[STEP 2/3] Preprocessing (split + transform)...")
    prep_result = run_preprocessing_pipeline()

    # Step 3: Model training
    print(f"\n[STEP 3/3] Training Random Forest (tune={tune})...")
    training_result = run_training_pipeline(prep_result, tune=tune)

    # Summary
    ev = training_result["evaluation_results"]
    print("\n" + "="*68)
    print("  TRAINING COMPLETE — Summary")
    print("="*68)
    print(f"  Algorithm   : Random Forest Classifier")
    print(f"  Threshold   : {training_result['threshold']:.4f}")
    print(f"  Accuracy    : {ev['accuracy']*100:.2f}%")
    print(f"  Precision   : {ev['precision_fraud']*100:.2f}%  (fraud class)")
    print(f"  Recall      : {ev['recall_fraud']*100:.2f}%  (fraud class)")
    print(f"  F1-Score    : {ev['f1_fraud']*100:.2f}%  (fraud class)")
    print(f"  ROC-AUC     : {ev['roc_auc']:.4f}")
    print(f"  PR-AUC      : {ev['pr_auc']:.4f}")
    print(f"  TP={ev['tp']}  FP={ev['fp']}  FN={ev['fn']}  TN={ev['tn']}")
    print("="*68)
    print("\nAll artefacts saved to models/")
    print("  - models/random_forest.pkl")
    print("  - models/preprocessor.pkl")
    print("  - models/model_metadata.json")
    print("  - models/feature_metadata.json")
    print("  - data/processed/train_data.csv")
    print("  - data/processed/test_data.csv")
    print("\nRun the app with:  streamlit run app.py\n")


if __name__ == "__main__":
    main()
