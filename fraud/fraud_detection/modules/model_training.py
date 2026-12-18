"""
modules/model_training.py
==========================
Model Training Module – Random Forest Only
Financial Fraud Detection Project

Trains a highly optimised Random Forest Classifier with:
- class_weight='balanced' to handle severe class imbalance (1.26% fraud rate)
- Hyperparameter tuning using RandomizedSearchCV on training data only
- Optimal classification threshold determined on validation data to maximise F1
- Saves model, metadata, and optimal threshold to models/

Note   : Dataset is synthetic.
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
)

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Default paths
# ──────────────────────────────────────────────────────────────────────────────
_BASE       = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR  = os.path.join(_BASE, "models")
MODEL_PATH  = os.path.join(MODELS_DIR, "random_forest.pkl")
META_PATH   = os.path.join(MODELS_DIR, "model_metadata.json")

# ──────────────────────────────────────────────────────────────────────────────
# Random Forest Configuration
# ──────────────────────────────────────────────────────────────────────────────

def get_rf_model() -> RandomForestClassifier:
    """
    Return a well-configured Random Forest for imbalanced fraud detection.

    Key design choices:
    - class_weight='balanced': weights each class inversely to its frequency.
      For 1.26% fraud rate this gives fraud samples ~79x more weight than
      genuine samples in the split criterion, forcing the trees to learn
      fraud patterns despite the small sample.
    - n_estimators=500: more trees -> lower variance, more stable probability estimates
    - max_depth=15: deep enough to capture complex interactions
    - min_samples_leaf=2: allows trees to fit to rare fraud patterns
    - max_features='sqrt': standard RF feature sampling for diversity
    - oob_score=True: out-of-bag estimate of generalisation error
    """
    return RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )


def tune_rf_model(X_train: np.ndarray,
                  y_train: np.ndarray,
                  n_iter: int = 20,
                  cv: int = 5) -> RandomForestClassifier:
    """
    Tune Random Forest hyperparameters using RandomizedSearchCV.
    Optimises for F1-score on the fraud class.

    Parameters
    ----------
    X_train, y_train : training data
    n_iter           : number of random parameter combinations to try
    cv               : number of CV folds

    Returns
    -------
    Best fitted RandomForestClassifier
    """
    param_dist = {
        "n_estimators":    [200, 300, 400, 500],
        "max_depth":       [10, 12, 15, 18, None],
        "min_samples_split": [2, 4, 6],
        "min_samples_leaf":  [1, 2, 3],
        "max_features":    ["sqrt", "log2"],
        "class_weight":    ["balanced", "balanced_subsample"],
    }

    base_rf = RandomForestClassifier(oob_score=True, random_state=42, n_jobs=-1)
    cv_strat = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        base_rf,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="f1",          # Optimise fraud F1
        cv=cv_strat,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )

    print(f"[MODEL TRAINING] Running RandomizedSearchCV ({n_iter} iters, {cv}-fold CV)...")
    search.fit(X_train, y_train)

    best = search.best_estimator_
    print(f"[MODEL TRAINING] Best CV F1 (fraud): {search.best_score_:.4f}")
    print(f"[MODEL TRAINING] Best params: {search.best_params_}")
    return best


def find_optimal_threshold(model: RandomForestClassifier,
                            X_val: np.ndarray,
                            y_val: np.ndarray) -> float:
    """
    Find the probability threshold that maximises the F1-score on the fraud class
    using the validation set only.

    Why threshold tuning matters:
    With a 1.26% fraud rate, the default 0.5 threshold is too conservative — the
    model assigns very low fraud probabilities to most transactions. By lowering
    the threshold, we can flag more true fraud at the cost of some false positives.
    The optimal threshold balances precision and recall according to F1.

    Returns
    -------
    float : optimal threshold (between 0 and 1)
    """
    probas = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.05, 0.60, 56)   # scan 0.05 to 0.60
    best_f1 = 0.0
    best_thresh = 0.30

    for t in thresholds:
        preds = (probas >= t).astype(int)
        f1 = f1_score(y_val, preds, pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1    = f1
            best_thresh = t

    print(f"[MODEL TRAINING] Optimal threshold: {best_thresh:.4f}  (val F1={best_f1:.4f})")
    return float(round(best_thresh, 4))


def evaluate_model(model: RandomForestClassifier,
                   X_test: np.ndarray,
                   y_test: np.ndarray,
                   threshold: float,
                   feature_names: list = None) -> dict:
    """
    Compute comprehensive evaluation metrics on the held-out test set.

    Parameters
    ----------
    model       : fitted RF
    X_test      : transformed test features
    y_test      : true labels
    threshold   : optimal classification threshold
    feature_names : for feature importance labelling

    Returns
    -------
    dict of evaluation results
    """
    probas = model.predict_proba(X_test)[:, 1]
    preds  = (probas >= threshold).astype(int)

    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    # ROC curve
    fpr_roc, tpr_roc, _ = roc_curve(y_test, probas)
    # Precision-Recall curve
    prec_pr, rec_pr, thresh_pr = precision_recall_curve(y_test, probas)

    results = {
        "accuracy":        float(accuracy_score(y_test, preds)),
        "precision_fraud": float(precision_score(y_test, preds, pos_label=1, zero_division=0)),
        "recall_fraud":    float(recall_score(y_test, preds, pos_label=1, zero_division=0)),
        "f1_fraud":        float(f1_score(y_test, preds, pos_label=1, zero_division=0)),
        "roc_auc":         float(roc_auc_score(y_test, probas)),
        "pr_auc":          float(average_precision_score(y_test, probas)),
        "threshold":       threshold,
        "confusion_matrix": cm.tolist(),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "classification_report": classification_report(y_test, preds,
                                                        target_names=["Genuine", "Fraud"],
                                                        zero_division=0),
        "roc_fpr":   fpr_roc.tolist(),
        "roc_tpr":   tpr_roc.tolist(),
        "pr_precision": prec_pr.tolist(),
        "pr_recall":    rec_pr.tolist(),
        "pr_thresholds": thresh_pr.tolist(),
        "y_test":        y_test.tolist() if hasattr(y_test, "tolist") else list(y_test),
        "y_pred":        preds.tolist(),
        "y_proba":       probas.tolist(),
    }

    # Feature importances
    if feature_names and hasattr(model, "feature_importances_"):
        fi = model.feature_importances_
        fi_sorted = sorted(zip(feature_names, fi), key=lambda x: x[1], reverse=True)
        results["feature_importances"] = [
            {"feature": name, "importance": float(imp)} for name, imp in fi_sorted
        ]

    print("\n[MODEL TRAINING] -- Test Set Evaluation ----------------------------------")
    print(f"  Threshold  : {threshold:.4f}")
    print(f"  Accuracy   : {results['accuracy']:.4f}")
    print(f"  Precision  : {results['precision_fraud']:.4f}")
    print(f"  Recall     : {results['recall_fraud']:.4f}")
    print(f"  F1-Score   : {results['f1_fraud']:.4f}")
    print(f"  ROC-AUC    : {results['roc_auc']:.4f}")
    print(f"  PR-AUC     : {results['pr_auc']:.4f}")
    print(f"  Confusion  : TP={tp} FP={fp} FN={fn} TN={tn}")
    print("--------------------------------------------------------------------------")

    return results


def save_model(model: RandomForestClassifier, path: str = MODEL_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[MODEL TRAINING] Model saved -> {path}")


def load_model(path: str = MODEL_PATH) -> RandomForestClassifier:
    with open(path, "rb") as f:
        return pickle.load(f)


def save_model_metadata(evaluation_results: dict, model_params: dict,
                        numerical_features: list, categorical_features: list,
                        path: str = META_PATH) -> None:
    """Save model metadata and evaluation results to JSON."""
    # Exclude large array results from JSON (keep only scalar/list metrics)
    meta = {
        "model_name":       "Random Forest",
        "algorithm":        "RandomForestClassifier",
        "threshold_selected_on": "validation",
        "test_set_untouched": True,
        "parameters":       model_params,
        "threshold":        evaluation_results["threshold"],
        "numerical_features":  numerical_features,
        "categorical_features": categorical_features,
        "metrics": {
            "accuracy":        evaluation_results["accuracy"],
            "precision_fraud": evaluation_results["precision_fraud"],
            "recall_fraud":    evaluation_results["recall_fraud"],
            "f1_fraud":        evaluation_results["f1_fraud"],
            "roc_auc":         evaluation_results["roc_auc"],
            "pr_auc":          evaluation_results["pr_auc"],
        },
        "confusion_matrix": evaluation_results["confusion_matrix"],
        "tp": evaluation_results["tp"],
        "tn": evaluation_results["tn"],
        "fp": evaluation_results["fp"],
        "fn": evaluation_results["fn"],
        "feature_importances": evaluation_results.get("feature_importances", []),
        "roc_fpr":          evaluation_results["roc_fpr"],
        "roc_tpr":          evaluation_results["roc_tpr"],
        "pr_precision":     evaluation_results["pr_precision"],
        "pr_recall":        evaluation_results["pr_recall"],
        "pr_thresholds":    evaluation_results["pr_thresholds"],
        "y_test":           evaluation_results["y_test"],
        "y_pred":           evaluation_results["y_pred"],
        "y_proba":          evaluation_results["y_proba"],
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[MODEL TRAINING] Metadata saved -> {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline runner
# ──────────────────────────────────────────────────────────────────────────────

def run_training_pipeline(preprocessing_result: dict,
                          models_dir: str = MODELS_DIR,
                          tune: bool = True) -> dict:
    """
    Train the Random Forest, find optimal threshold, evaluate, and save.

    Parameters
    ----------
    preprocessing_result : dict from preprocessing.run_preprocessing_pipeline()
    models_dir           : where to save model artefacts
    tune                 : if True, run RandomizedSearchCV; else use default params

    Returns
    -------
    dict with model, threshold, evaluation_results
    """
    print("\n" + "="*68)
    print("  MODEL TRAINING PIPELINE — Random Forest Classifier")
    print("="*68)

    X_train_all = preprocessing_result["X_train"]
    y_train_all = np.array(preprocessing_result["y_train"])
    X_test  = preprocessing_result["X_test"]
    y_test  = np.array(preprocessing_result["y_test"])

    # Reserve a stratified validation subset from the training data for threshold
    # selection. The held-out test set is never used to choose the threshold.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_all, y_train_all, test_size=0.20, stratify=y_train_all,
        random_state=42
    )
    numerical_features   = preprocessing_result["numerical_features"]
    categorical_features = preprocessing_result["categorical_features"]
    feature_names_out    = preprocessing_result["feature_names_out"]

    print(f"[MODEL TRAINING] Fit samples      : {len(y_train):,}  "
          f"(Genuine={int((y_train==0).sum()):,}  Fraud={int((y_train==1).sum()):,})")
    print(f"[MODEL TRAINING] Validation samples: {len(y_val):,}  "
          f"(Genuine={int((y_val==0).sum()):,}  Fraud={int((y_val==1).sum()):,})")
    print(f"[MODEL TRAINING] Test samples    : {len(y_test):,}  "
          f"(Genuine={int((y_test==0).sum()):,}  Fraud={int((y_test==1).sum()):,})")

    # Train model
    if tune:
        model = tune_rf_model(X_train, y_train, n_iter=20, cv=5)
    else:
        model = get_rf_model()
        print("[MODEL TRAINING] Training Random Forest with default configuration...")
        model.fit(X_train, y_train)

    # Cross-validation sanity check (fraud F1 on training folds)
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(model, X_train, y_train,
                            cv=cv_strat, scoring="f1", n_jobs=-1)
    print(f"[MODEL TRAINING] 5-fold CV F1 (fraud): {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

    # Select the decision threshold using validation data only.
    threshold = find_optimal_threshold(model, X_val, y_val)

    # Final evaluation on the untouched held-out test set.
    eval_results = evaluate_model(model, X_test, y_test, threshold, feature_names_out)

    # Save artefacts
    model_path = os.path.join(models_dir, "random_forest.pkl")
    meta_path  = os.path.join(models_dir, "model_metadata.json")
    save_model(model, model_path)

    model_params = {
        k: (v if not hasattr(v, "item") else v.item())
        for k, v in model.get_params().items()
    }
    save_model_metadata(eval_results, model_params,
                        numerical_features, categorical_features, meta_path)

    # Save best model name (for prediction.py compatibility)
    with open(os.path.join(models_dir, "best_model_name.txt"), "w") as f:
        f.write("Random Forest")

    print("\n[MODEL TRAINING] Done Training complete.\n")
    return {
        "model":              model,
        "threshold":          threshold,
        "evaluation_results": eval_results,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from modules.preprocessing import run_preprocessing_pipeline

    prep = run_preprocessing_pipeline()
    result = run_training_pipeline(prep, tune=True)
    print(f"\nFinal threshold  : {result['threshold']}")
    print(f"Final F1 (fraud) : {result['evaluation_results']['f1_fraud']:.4f}")
