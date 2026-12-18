"""
modules/eda.py
==============
Exploratory Data Analysis (EDA) Module for Financial Fraud Detection Project.

This module generates and saves visualisations covering:
    1. Class distribution (fraud vs genuine)
    2. Numerical feature distributions split by class
    3. Box plots for key numerical features
    4. Categorical feature breakdown by fraud label
    5. Correlation heatmap of numerical features
    6. Transaction amount vs distance scatter plot

All figures are saved to reports/figures/.

Dataset: Synthetic — 9,000 transaction records
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ──────────────────────────────────────────────────────────────────────────────
# Default paths
# ──────────────────────────────────────────────────────────────────────────────
CLEANED_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data",
                                 "processed", "cleaned_data.csv")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")

# ──────────────────────────────────────────────────────────────────────────────
# Style configuration
# ──────────────────────────────────────────────────────────────────────────────
# Colourblind-friendly palette: genuine = blue, fraud = red
COLORS = {0: "#4C72B0", 1: "#DD4444"}
LABEL_MAP = {0: "Genuine", 1: "Fraudulent"}
plt.rcParams.update({
    "figure.dpi": 100,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})


# ──────────────────────────────────────────────────────────────────────────────
# Helper
# ──────────────────────────────────────────────────────────────────────────────
def _save_fig(fig: plt.Figure, name: str, figures_dir: str) -> str:
    """Save figure to PNG and close it. Returns saved path."""
    os.makedirs(figures_dir, exist_ok=True)
    path = os.path.join(figures_dir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# Individual plot functions
# ──────────────────────────────────────────────────────────────────────────────

def plot_class_distribution(df: pd.DataFrame, figures_dir: str = FIGURES_DIR) -> str:
    """
    Bar chart showing the number of genuine vs fraudulent transactions.
    Includes exact counts and percentages as labels.
    """
    counts = df["is_fraud"].value_counts().sort_index()
    labels = [LABEL_MAP[i] for i in counts.index]
    colors = [COLORS[i] for i in counts.index]
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 30,
                f"{count:,}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Class Distribution: Genuine vs Fraudulent Transactions")
    ax.set_ylabel("Number of Transactions")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = _save_fig(fig, "01_class_distribution.png", figures_dir)
    print(f"[EDA] Saved: {path}")
    return path


def plot_numerical_distributions(df: pd.DataFrame, figures_dir: str = FIGURES_DIR) -> str:
    """
    Overlapping histograms (KDE) for each numerical feature, coloured by class.
    Displays 7 numerical features in a 2×4 grid.
    """
    numerical_cols = [
        "transaction_amount", "transactions_last_24h", "distance_from_home_km",
        "international_transaction", "failed_attempts", "account_age_days", "transaction_hour"
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for i, col in enumerate(numerical_cols):
        ax = axes[i]
        for label in [0, 1]:
            subset = df[df["is_fraud"] == label][col].dropna()
            # Use KDE only if >1 unique value
            use_kde = subset.nunique() > 5
            ax.hist(subset, bins=30, alpha=0.5, color=COLORS[label],
                    label=LABEL_MAP[label], density=True, edgecolor="none")
            if use_kde:
                try:
                    subset.plot.kde(ax=ax, color=COLORS[label], linewidth=2)
                except Exception:
                    pass
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8)

    # Hide the unused 8th subplot
    axes[-1].set_visible(False)

    fig.suptitle("Numerical Feature Distributions by Class", fontsize=15, y=1.01)
    fig.tight_layout()
    path = _save_fig(fig, "02_numerical_distributions.png", figures_dir)
    print(f"[EDA] Saved: {path}")
    return path


def plot_boxplots(df: pd.DataFrame, figures_dir: str = FIGURES_DIR) -> str:
    """
    Box plots for key continuous numerical features, split by fraud class.
    Useful for spotting outliers and median differences.
    """
    cont_cols = [
        "transaction_amount", "distance_from_home_km", "account_age_days",
        "transactions_last_24h", "failed_attempts"
    ]
    fig, axes = plt.subplots(1, len(cont_cols), figsize=(18, 5))

    for ax, col in zip(axes, cont_cols):
        data_genuine = df[df["is_fraud"] == 0][col].dropna()
        data_fraud   = df[df["is_fraud"] == 1][col].dropna()
        bp = ax.boxplot(
            [data_genuine, data_fraud],
            tick_labels=["Genuine", "Fraud"],
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 2},
            boxprops={"linewidth": 1.2},
        )
        bp["boxes"][0].set_facecolor(COLORS[0])
        bp["boxes"][1].set_facecolor(COLORS[1])
        for patch in bp["boxes"]:
            patch.set_alpha(0.7)
        ax.set_title(col.replace("_", " ").title())
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Box Plots — Key Numerical Features by Class", fontsize=14)
    fig.tight_layout()
    path = _save_fig(fig, "03_boxplots.png", figures_dir)
    print(f"[EDA] Saved: {path}")
    return path


def plot_categorical_breakdown(df: pd.DataFrame, figures_dir: str = FIGURES_DIR) -> str:
    """
    Stacked bar charts showing fraud rate per category for each categorical feature.
    """
    cat_cols = ["merchant_category", "payment_method", "country", "device_type"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, cat_cols):
        # Compute genuine / fraud counts per category
        counts = df.groupby([col, "is_fraud"]).size().unstack(fill_value=0)
        counts.columns = [LABEL_MAP[c] for c in counts.columns]

        # Sort by fraud count descending
        if "Fraudulent" in counts.columns:
            counts = counts.sort_values("Fraudulent", ascending=False)

        counts.plot(kind="bar", ax=ax,
                    color=[COLORS[0], COLORS[1]],
                    edgecolor="white", width=0.7)
        ax.set_title(f"{col.replace('_', ' ').title()} by Fraud Class")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=9)

    fig.suptitle("Categorical Features — Transaction Counts by Class", fontsize=15)
    fig.tight_layout()
    path = _save_fig(fig, "04_categorical_breakdown.png", figures_dir)
    print(f"[EDA] Saved: {path}")
    return path


def plot_fraud_rates_categorical(df: pd.DataFrame, figures_dir: str = FIGURES_DIR) -> str:
    """
    Horizontal bar charts showing fraud RATE (%) per category value.
    """
    cat_cols = ["merchant_category", "payment_method", "country", "device_type"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, cat_cols):
        fraud_rate = (
            df.groupby(col)["is_fraud"]
            .mean()
            .mul(100)
            .sort_values(ascending=True)
        )
        bars = ax.barh(fraud_rate.index, fraud_rate.values,
                       color="#DD4444", alpha=0.75, edgecolor="white")
        for bar, val in zip(bars, fraud_rate.values):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=9)
        ax.set_title(f"Fraud Rate by {col.replace('_', ' ').title()}")
        ax.set_xlabel("Fraud Rate (%)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Fraud Rate (%) per Category", fontsize=15)
    fig.tight_layout()
    path = _save_fig(fig, "05_fraud_rates_categorical.png", figures_dir)
    print(f"[EDA] Saved: {path}")
    return path


def plot_correlation_heatmap(df: pd.DataFrame, figures_dir: str = FIGURES_DIR) -> str:
    """
    Pearson correlation heatmap for numerical features (including is_fraud).
    """
    num_cols = [
        "transaction_amount", "transactions_last_24h", "distance_from_home_km",
        "international_transaction", "failed_attempts", "account_age_days",
        "transaction_hour", "is_fraud"
    ]
    # Include derived datetime features if present
    for c in ["transaction_weekday", "transaction_month"]:
        if c in df.columns:
            num_cols.append(c)

    corr = df[num_cols].corr(method="pearson")
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, linewidths=0.5, linecolor="white",
        annot_kws={"size": 9}, ax=ax,
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Pearson Correlation Heatmap — Numerical Features", fontsize=14, pad=12)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    path = _save_fig(fig, "06_correlation_heatmap.png", figures_dir)
    print(f"[EDA] Saved: {path}")
    return path


def plot_amount_vs_distance(df: pd.DataFrame, figures_dir: str = FIGURES_DIR) -> str:
    """
    Scatter plot: Transaction Amount vs Distance from Home, coloured by fraud label.
    Alpha blending used to handle overplotting.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for label in [0, 1]:
        subset = df[df["is_fraud"] == label]
        ax.scatter(
            subset["distance_from_home_km"],
            subset["transaction_amount"],
            c=COLORS[label], label=LABEL_MAP[label],
            alpha=0.3, s=15, edgecolors="none"
        )
    ax.set_xlabel("Distance from Home (km)")
    ax.set_ylabel("Transaction Amount")
    ax.set_title("Transaction Amount vs Distance from Home")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = _save_fig(fig, "07_amount_vs_distance.png", figures_dir)
    print(f"[EDA] Saved: {path}")
    return path


def plot_transaction_hour(df: pd.DataFrame, figures_dir: str = FIGURES_DIR) -> str:
    """
    Line chart: Number of genuine vs fraudulent transactions per hour of day.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    for label in [0, 1]:
        hourly = df[df["is_fraud"] == label]["transaction_hour"].value_counts().sort_index()
        ax.plot(hourly.index, hourly.values, marker="o", markersize=4,
                label=LABEL_MAP[label], color=COLORS[label], linewidth=2)
    ax.set_xlabel("Transaction Hour (0–23)")
    ax.set_ylabel("Number of Transactions")
    ax.set_title("Transaction Volume by Hour of Day")
    ax.set_xticks(range(0, 24))
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = _save_fig(fig, "08_transaction_hour.png", figures_dir)
    print(f"[EDA] Saved: {path}")
    return path


def plot_weekday_month(df: pd.DataFrame, figures_dir: str = FIGURES_DIR) -> list:
    """
    Two bar charts: Fraud counts by weekday and by month.
    Only generated if transaction_weekday and transaction_month columns exist.
    """
    paths = []
    if "transaction_weekday" not in df.columns or "transaction_month" not in df.columns:
        print("[EDA] Skipping weekday/month plots — columns not found.")
        return paths

    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Weekday
    for label in [0, 1]:
        wday = df[df["is_fraud"] == label]["transaction_weekday"].value_counts().sort_index()
        axes[0].bar(
            [day_names[d] for d in wday.index],
            wday.values, alpha=0.6, label=LABEL_MAP[label], color=COLORS[label]
        )
    axes[0].set_title("Transaction Counts by Weekday")
    axes[0].set_xlabel("Day of Week")
    axes[0].legend()
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Month
    for label in [0, 1]:
        mth = df[df["is_fraud"] == label]["transaction_month"].value_counts().sort_index()
        axes[1].bar(
            [month_names[m - 1] for m in mth.index],
            mth.values, alpha=0.6, label=LABEL_MAP[label], color=COLORS[label]
        )
    axes[1].set_title("Transaction Counts by Month")
    axes[1].set_xlabel("Month")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend()
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("Temporal Patterns in Transactions", fontsize=14)
    fig.tight_layout()
    path = _save_fig(fig, "09_weekday_month.png", figures_dir)
    print(f"[EDA] Saved: {path}")
    paths.append(path)
    return paths


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline runner
# ──────────────────────────────────────────────────────────────────────────────

def run_eda_pipeline(cleaned_path: str = CLEANED_DATA_PATH,
                     figures_dir: str = FIGURES_DIR) -> list:
    """
    Run all EDA plots in sequence.

    Parameters
    ----------
    cleaned_path : str
        Path to cleaned_data.csv.
    figures_dir : str
        Directory where PNG files will be saved.

    Returns
    -------
    list
        Paths to all saved figure files.
    """
    print("\n" + "="*68)
    print("  EDA PIPELINE — Financial Fraud Detection")
    print("="*68)

    df = pd.read_csv(cleaned_path)
    print(f"[EDA] Loaded {len(df):,} rows from {cleaned_path}")

    saved = []
    saved.append(plot_class_distribution(df, figures_dir))
    saved.append(plot_numerical_distributions(df, figures_dir))
    saved.append(plot_boxplots(df, figures_dir))
    saved.append(plot_categorical_breakdown(df, figures_dir))
    saved.append(plot_fraud_rates_categorical(df, figures_dir))
    saved.append(plot_correlation_heatmap(df, figures_dir))
    saved.append(plot_amount_vs_distance(df, figures_dir))
    saved.append(plot_transaction_hour(df, figures_dir))
    saved.extend(plot_weekday_month(df, figures_dir))

    print(f"\n[EDA] ✓ {len(saved)} figures saved to {figures_dir}\n")
    return saved


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_eda_pipeline()
