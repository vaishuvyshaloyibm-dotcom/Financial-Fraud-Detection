"""
modules/model_evaluation.py
============================
Model Evaluation Module for Financial Fraud Detection Project.

Evaluates trained classifiers using metrics appropriate for imbalanced datasets:
    - Precision, Recall, F1-score (per class + macro/weighted)
    - ROC-AUC
    - PR-AUC / Average Precision
    - Confusion Matrix
    - Classification Report
    - Comparative summary table

Important: Accuracy is NOT used as the primary metric because a classifier
that predicts "genuine" for every transaction would achieve ~90%+ accuracy
on an imbalanced dataset — an entirely misleading result.

All evaluation artefacts are saved to reports/.

"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Default paths
# ──────────────────────────────────────────────────────────────────────────────
MODELS_DIR    = os.path.join(os.path.dirname(__file__), "..", "models")
FIGURES_DIR   = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
REPORT_PATH   = os.path.join(os.path.dirname(__file__), "..", "reports",
                             "model_evaluation_report.txt")

# Colourblind-safe palette for models
MODEL_COLORS = {
    "Logistic Regression": "#4C72B0",
    "Decision Tree":       "#55A868",
    "Random Forest":       "#C44E52",
    "Gradient Boosting":   "#8172B2",
}


# ──────────────────────────────────────────────────────────────────────────────
# Core evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   model_name: str) -> dict:
    """
    Evaluate a single trained model on the test set.

    Parameters
    ----------
    model : fitted sklearn estimator
    X_test : np.ndarray
    y_test : np.ndarray or pd.Series
    model_name : str

    Returns
    -------
    dict with keys:
        name, accuracy, precision, recall, f1,
        roc_auc, pr_auc, y_pred, y_proba,
        classification_report_str, confusion_matrix
    """
    y_arr = np.array(y_test)
    y_pred = model.predict(X_test)

    # Probability scores for ROC / PR curves
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        # Scale decision function to [0,1] range for consistency
        df_scores = model.decision_function(X_test)
        y_proba = (df_scores - df_scores.min()) / (df_scores.max() - df_scores.min() + 1e-9)
    else:
        y_proba = y_pred.astype(float)

    # Metrics — focus on the FRAUD class (pos_label=1)
    acc     = accuracy_score(y_arr, y_pred)
    prec    = precision_score(y_arr, y_pred, pos_label=1, zero_division=0)
    rec     = recall_score(y_arr, y_pred, pos_label=1, zero_division=0)
    f1      = f1_score(y_arr, y_pred, pos_label=1, zero_division=0)
    roc_auc = roc_auc_score(y_arr, y_proba)
    pr_auc  = average_precision_score(y_arr, y_proba)
    cm      = confusion_matrix(y_arr, y_pred)
    cr      = classification_report(y_arr, y_pred,
                                    target_names=["Genuine", "Fraudulent"],
                                    zero_division=0)

    return {
        "name": model_name,
        "accuracy":           round(acc, 4),
        "precision_fraud":    round(prec, 4),
        "recall_fraud":       round(rec, 4),
        "f1_fraud":           round(f1, 4),
        "roc_auc":            round(roc_auc, 4),
        "pr_auc":             round(pr_auc, 4),
        "y_pred":             y_pred,
        "y_proba":            y_proba,
        "classification_report_str": cr,
        "confusion_matrix":   cm,
    }


def evaluate_all_models(trained_models: dict,
                        X_test: np.ndarray,
                        y_test: np.ndarray) -> dict:
    """Evaluate all trained models and return results dict keyed by model name."""
    results = {}
    for name, model in trained_models.items():
        print(f"[EVALUATION] Evaluating: {name} ...", end=" ")
        res = evaluate_model(model, X_test, y_test, name)
        print(f"ROC-AUC={res['roc_auc']:.4f}  PR-AUC={res['pr_auc']:.4f}  "
              f"F1(fraud)={res['f1_fraud']:.4f}")
        results[name] = res
    return results


def build_comparison_table(results: dict) -> pd.DataFrame:
    """
    Create a summary DataFrame comparing all models on key metrics.
    Sorted by F1 score on the fraud class (descending).
    """
    rows = []
    for name, r in results.items():
        rows.append({
            "Model":             name,
            "Accuracy":          r["accuracy"],
            "Precision (Fraud)": r["precision_fraud"],
            "Recall (Fraud)":    r["recall_fraud"],
            "F1 (Fraud)":        r["f1_fraud"],
            "ROC-AUC":           r["roc_auc"],
            "PR-AUC":            r["pr_auc"],
        })
    df = pd.DataFrame(rows).sort_values("F1 (Fraud)", ascending=False).reset_index(drop=True)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Visualisation helpers
# ──────────────────────────────────────────────────────────────────────────────

def _save_fig(fig, name: str, figures_dir: str) -> str:
    os.makedirs(figures_dir, exist_ok=True)
    path = os.path.join(figures_dir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrices(results: dict, y_test: np.ndarray,
                            figures_dir: str = FIGURES_DIR) -> str:
    """
    2×2 grid of confusion matrices for all four models.
    """
    names = list(results.keys())
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for ax, name in zip(axes, names):
        cm = results[name]["confusion_matrix"]
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Genuine", "Fraud"],
            yticklabels=["Genuine", "Fraud"],
            linewidths=0.5, linecolor="white",
            annot_kws={"size": 12, "fontweight": "bold"}
        )
        tn, fp, fn, tp = cm.ravel()
        ax.set_title(f"{name}\nTP={tp}  FP={fp}  FN={fn}  TN={tn}", fontsize=11)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Actual", fontsize=10)

    fig.suptitle("Confusion Matrices — All Models (Test Set)", fontsize=14, y=1.01)
    fig.tight_layout()
    path = _save_fig(fig, "10_confusion_matrices.png", figures_dir)
    print(f"[EVALUATION] Saved: {path}")
    return path


def plot_roc_curves(results: dict, y_test: np.ndarray,
                   figures_dir: str = FIGURES_DIR) -> str:
    """ROC curves for all models on a single chart."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.50)")

    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
        ax.plot(fpr, tpr,
                label=f"{name}  (AUC={r['roc_auc']:.4f})",
                color=MODEL_COLORS.get(name, None), linewidth=2)

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves — Model Comparison")
    ax.legend(loc="lower right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = _save_fig(fig, "11_roc_curves.png", figures_dir)
    print(f"[EVALUATION] Saved: {path}")
    return path


def plot_pr_curves(results: dict, y_test: np.ndarray,
                  figures_dir: str = FIGURES_DIR) -> str:
    """
    Precision-Recall curves for all models.
    PR-AUC is especially useful for imbalanced datasets because it focuses
    on the minority class (fraud) without being influenced by the large number
    of true negatives.
    """
    baseline_pr = np.array(y_test).mean()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.axhline(baseline_pr, color="k", linestyle="--", linewidth=1,
               label=f"Random baseline ({baseline_pr:.3f})")

    for name, r in results.items():
        prec, rec, _ = precision_recall_curve(y_test, r["y_proba"])
        ax.plot(rec, prec,
                label=f"{name}  (AP={r['pr_auc']:.4f})",
                color=MODEL_COLORS.get(name, None), linewidth=2)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Model Comparison")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = _save_fig(fig, "12_pr_curves.png", figures_dir)
    print(f"[EVALUATION] Saved: {path}")
    return path


def plot_metrics_comparison(comparison_df: pd.DataFrame,
                            figures_dir: str = FIGURES_DIR) -> str:
    """
    Grouped bar chart comparing all models across key metrics.
    """
    metrics = ["Precision (Fraud)", "Recall (Fraud)", "F1 (Fraud)", "ROC-AUC", "PR-AUC"]
    models  = comparison_df["Model"].tolist()
    x       = np.arange(len(metrics))
    width   = 0.18

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, model in enumerate(models):
        row    = comparison_df[comparison_df["Model"] == model].iloc[0]
        values = [row[m] for m in metrics]
        offset = (i - len(models) / 2 + 0.5) * width
        bars   = ax.bar(x + offset, values, width,
                        label=model, color=MODEL_COLORS.get(model, None),
                        alpha=0.85, edgecolor="white")
        # Value labels
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_title("Model Performance Comparison", fontsize=14)
    ax.set_ylabel("Score")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = _save_fig(fig, "13_metrics_comparison.png", figures_dir)
    print(f"[EVALUATION] Saved: {path}")
    return path


def plot_feature_importance(trained_models: dict,
                            feature_names: list,
                            figures_dir: str = FIGURES_DIR,
                            top_n: int = 15) -> str:
    """
    Feature importance bar chart for tree-based models (RF and GBM).
    Logistic Regression uses |coefficient| as importance proxy.
    """
    tree_models = {k: v for k, v in trained_models.items()
                   if k in ("Random Forest", "Gradient Boosting")}
    if not tree_models:
        return ""

    n_models = len(tree_models)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 7))
    if n_models == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, tree_models.items()):
        importances = model.feature_importances_
        if len(importances) != len(feature_names):
            ax.text(0.5, 0.5, "Feature names mismatch", transform=ax.transAxes,
                    ha="center")
            continue
        fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)
        fi_top = fi.head(top_n)
        fi_top.sort_values().plot.barh(ax=ax, color=MODEL_COLORS.get(name, "#555"),
                                       alpha=0.8, edgecolor="white")
        ax.set_title(f"{name} — Top {top_n} Features")
        ax.set_xlabel("Importance Score")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Feature Importances (Tree-Based Models)", fontsize=14)
    fig.tight_layout()
    path = _save_fig(fig, "14_feature_importance.png", figures_dir)
    print(f"[EVALUATION] Saved: {path}")
    return path


# ──────────────────────────────────────────────────────────────────────────────
# Report builder
# ──────────────────────────────────────────────────────────────────────────────

def build_evaluation_report(results: dict, comparison_df: pd.DataFrame,
                             y_test: np.ndarray) -> str:
    """
    Build a plain-text evaluation report.
    """
    lines = []
    sep = "="*68

    lines.append(f"\n{sep}")
    lines.append("MODEL EVALUATION REPORT — FINANCIAL FRAUD DETECTION")
    lines.append(sep)
    lines.append(f"Test set size    : {len(y_test):,}")
    lines.append(f"Genuine (0)      : {int((np.array(y_test)==0).sum()):,}")
    lines.append(f"Fraudulent (1)   : {int((np.array(y_test)==1).sum()):,}")
    lines.append(f"Fraud rate       : {np.array(y_test).mean()*100:.2f}%")
    lines.append(f"Primary metrics  : F1 (Fraud), ROC-AUC, PR-AUC")
    lines.append(f"Note             : Accuracy is not used as primary metric")
    lines.append(f"                   due to class imbalance.\n")

    # Comparison table
    lines.append(f"\n{'─'*68}")
    lines.append("COMPARISON TABLE")
    lines.append(f"{'─'*68}")
    lines.append(comparison_df.to_string(index=False))

    # Per-model details
    for name, r in results.items():
        lines.append(f"\n{sep}")
        lines.append(f"MODEL: {name}")
        lines.append(sep)
        lines.append(r["classification_report_str"])
        lines.append(f"ROC-AUC : {r['roc_auc']}")
        lines.append(f"PR-AUC  : {r['pr_auc']}")
        cm = r["confusion_matrix"]
        tn, fp, fn, tp = cm.ravel()
        lines.append(f"Confusion Matrix:")
        lines.append(f"  [[TN={tn:5d}  FP={fp:5d}]")
        lines.append(f"   [FN={fn:5d}  TP={tp:5d}]]")
        lines.append(f"  True Negatives  (Genuine correctly identified): {tn}")
        lines.append(f"  False Positives (Genuine flagged as Fraud)    : {fp}")
        lines.append(f"  False Negatives (Fraud missed)                : {fn}")
        lines.append(f"  True Positives  (Fraud correctly detected)    : {tp}")

    # Best model
    best = comparison_df.iloc[0]["Model"]
    lines.append(f"\n{sep}")
    lines.append("BEST MODEL (by F1 score on fraud class)")
    lines.append(sep)
    lines.append(f"  {best}")
    lines.append(f"  F1 (Fraud) : {comparison_df.iloc[0]['F1 (Fraud)']}")
    lines.append(f"  ROC-AUC    : {comparison_df.iloc[0]['ROC-AUC']}")
    lines.append(f"  PR-AUC     : {comparison_df.iloc[0]['PR-AUC']}")
    lines.append("\nNote: Results are specific to this synthetic dataset and do")
    lines.append("      not generalise to real-world financial fraud detection.\n")

    return "\n".join(lines)


def save_report(report_text: str, path: str = REPORT_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"[EVALUATION] Report saved to:\n  {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline runner
# ──────────────────────────────────────────────────────────────────────────────

def run_evaluation_pipeline(trained_models: dict,
                             preprocessing_result: dict,
                             figures_dir: str = FIGURES_DIR,
                             report_path: str = REPORT_PATH) -> dict:
    """
    Run the complete evaluation pipeline.

    Parameters
    ----------
    trained_models : dict
        name → fitted estimator (output of model_training.run_training_pipeline).
    preprocessing_result : dict
        Output of preprocessing.run_preprocessing_pipeline().
    figures_dir, report_path : str

    Returns
    -------
    dict:
        'results'        → per-model eval dicts
        'comparison_df'  → comparison DataFrame
        'best_model'     → name of best model
    """
    print("\n" + "="*68)
    print("  MODEL EVALUATION PIPELINE — Financial Fraud Detection")
    print("="*68)

    X_test  = preprocessing_result["X_test"]
    y_test  = preprocessing_result["y_test"]
    feature_names = preprocessing_result.get("feature_names_out", [])

    results = evaluate_all_models(trained_models, X_test, y_test)

    comparison_df = build_comparison_table(results)
    print("\n[EVALUATION] Summary:")
    print(comparison_df.to_string(index=False))

    # Save plots
    plot_confusion_matrices(results, y_test, figures_dir)
    plot_roc_curves(results, y_test, figures_dir)
    plot_pr_curves(results, y_test, figures_dir)
    plot_metrics_comparison(comparison_df, figures_dir)
    if feature_names:
        plot_feature_importance(trained_models, feature_names, figures_dir)

    # Save text report
    report_text = build_evaluation_report(results, comparison_df, y_test)
    save_report(report_text, report_path)

    best_model = comparison_df.iloc[0]["Model"]
    print(f"\n[EVALUATION] ✓ Best model: {best_model}\n")

    # Save best model name for prediction module
    best_path = os.path.join(MODELS_DIR, "best_model_name.txt")
    with open(best_path, "w") as f:
        f.write(best_model)

    return {
        "results": results,
        "comparison_df": comparison_df,
        "best_model": best_model,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from modules.preprocessing import run_preprocessing_pipeline
    from modules.model_training import run_training_pipeline

    prep    = run_preprocessing_pipeline()
    trained = run_training_pipeline(prep)
    run_evaluation_pipeline(trained, prep)
