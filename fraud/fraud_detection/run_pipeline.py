"""
run_pipeline.py
===============
End-to-End Training Pipeline for Financial Fraud Detection Project.

This script:
    1. Copies the original dataset to data/raw/ (preserving the original)
    2. Runs data cleaning  → saves cleaned_data.csv
    3. Runs EDA            → saves all figures to reports/figures/
    4. Runs statistical analysis → saves report to reports/
    5. Runs preprocessing  → saves preprocessor.pkl + train/test CSVs
    6. Runs model training → saves all 4 model .pkl files
    7. Runs model evaluation → saves evaluation report + eval figures

After this script completes successfully, launch the Streamlit dashboard:
    streamlit run app.py

Usage:
    python run_pipeline.py                     # Standard run (no SMOTENC)
    python run_pipeline.py --smotenc           # With SMOTENC resampling

"""

import os
import sys
import shutil
import argparse
import io

# Force UTF-8 output on Windows to handle Unicode characters in print statements
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ("utf-8", "utf8"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ──────────────────────────────────────────────────────────────────────────────
# Path setup
# ──────────────────────────────────────────────────────────────────────────────
# This script lives at fraud_detection/run_pipeline.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# Original uploaded dataset location
ORIGINAL_DATASET = r"c:\3rd BCA\excel\financial_fraud_detection_9000_synthetic.csv"

# Project dataset location (read-only copy)
RAW_DATA_DIR  = os.path.join(BASE_DIR, "data", "raw")
RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, "financial_fraud_detection_9000_synthetic.csv")


def copy_dataset():
    """
    Copy the original uploaded CSV to data/raw/ if not already present.
    The original file is preserved at its source location.
    """
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    if not os.path.exists(RAW_DATA_PATH):
        if os.path.exists(ORIGINAL_DATASET):
            shutil.copy2(ORIGINAL_DATASET, RAW_DATA_PATH)
            print(f"[SETUP] Dataset copied to: {RAW_DATA_PATH}")
        else:
            print(f"[SETUP] WARNING: Original dataset not found at:\n  {ORIGINAL_DATASET}")
            print("         Please place the CSV at the above path and re-run.")
            sys.exit(1)
    else:
        print(f"[SETUP] Dataset already present at: {RAW_DATA_PATH}")


def main(use_smotenc: bool = False):
    """
    Run the complete training and evaluation pipeline.

    Parameters
    ----------
    use_smotenc : bool
        If True, apply SMOTENC to training data before model fitting.
    """
    print("\n" + "#"*68)
    print("#  FINANCIAL FRAUD DETECTION — FULL PIPELINE")
    print("#  Dataset: Synthetic (9,000 records)")
    print("#  Note: Results are for educational purposes only.")
    print("#"*68 + "\n")

    # ── Step 0: Copy dataset ──────────────────────────────────────────────────
    copy_dataset()

    # ── Step 1: Data Cleaning ─────────────────────────────────────────────────
    from modules.data_cleaning import run_cleaning_pipeline
    cleaned_df = run_cleaning_pipeline(raw_path=RAW_DATA_PATH)

    # ── Step 2: EDA ───────────────────────────────────────────────────────────
    from modules.eda import run_eda_pipeline
    eda_paths = run_eda_pipeline()
    print(f"[PIPELINE] EDA: {len(eda_paths)} figures generated.")

    # ── Step 3: Statistical Analysis ─────────────────────────────────────────
    from modules.statistical_analysis import run_statistical_analysis
    stats_results = run_statistical_analysis()
    print("[PIPELINE] Statistical analysis: complete.")

    # ── Step 4: Preprocessing ─────────────────────────────────────────────────
    from modules.preprocessing import run_preprocessing_pipeline
    prep_result = run_preprocessing_pipeline()

    # ── Step 5: Model Training ─────────────────────────────────────────────────
    from modules.model_training import run_training_pipeline
    trained_models = run_training_pipeline(prep_result, use_smotenc=use_smotenc)

    # ── Step 6: Model Evaluation ───────────────────────────────────────────────
    from modules.model_evaluation import run_evaluation_pipeline
    eval_result = run_evaluation_pipeline(trained_models, prep_result)

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "#"*68)
    print("#  PIPELINE COMPLETE")
    print("#"*68)
    print(f"  Best Model        : {eval_result['best_model']}")
    best_metrics = eval_result["comparison_df"].iloc[0]
    print(f"  F1 (Fraud class)  : {best_metrics['F1 (Fraud)']}")
    print(f"  ROC-AUC           : {best_metrics['ROC-AUC']}")
    print(f"  PR-AUC            : {best_metrics['PR-AUC']}")
    print()
    print("  Artefacts saved:")
    print(f"    data/processed/cleaned_data.csv")
    print(f"    data/processed/train_data.csv")
    print(f"    data/processed/test_data.csv")
    print(f"    models/preprocessor.pkl")
    print(f"    models/logistic_regression.pkl")
    print(f"    models/decision_tree.pkl")
    print(f"    models/random_forest.pkl")
    print(f"    models/gradient_boosting.pkl")
    print(f"    models/best_model_name.txt")
    print(f"    reports/statistical_analysis_report.txt")
    print(f"    reports/model_evaluation_report.txt")
    print(f"    reports/figures/ (14+ figures)")
    print()
    print("  Next step:")
    print("    streamlit run app.py")
    print("#"*68 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the Financial Fraud Detection training pipeline."
    )
    parser.add_argument(
        "--smotenc",
        action="store_true",
        help="Apply SMOTENC oversampling to training data (requires imbalanced-learn)."
    )
    args = parser.parse_args()
    main(use_smotenc=args.smotenc)
