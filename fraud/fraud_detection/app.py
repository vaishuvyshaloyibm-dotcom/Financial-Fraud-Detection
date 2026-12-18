"""
app.py
======
Financial Fraud Detection System — Professional Streamlit Dashboard
Dashboards:
  1. Executive Overview
  2. Fraud Pattern Analysis
  3. Statistical Analysis
  4. Random Forest Model Performance
  5. Manual Fraud Detection (single + multiple transactions)
  6. Batch Fraud Detection (CSV upload)

Run:  streamlit run app.py

Note   : Dataset is synthetic. All findings are for demonstration only.
"""

import os
import sys
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_PATH   = os.path.join(BASE_DIR, "data", "raw", "financial_fraud_detection_9000_synthetic.csv")
CLEANED_PATH    = os.path.join(BASE_DIR, "data", "processed", "cleaned_data.csv")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
MODEL_PATH      = os.path.join(MODELS_DIR, "random_forest.pkl")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")
META_PATH       = os.path.join(MODELS_DIR, "model_metadata.json")
FEATURE_META_PATH = os.path.join(MODELS_DIR, "feature_metadata.json")

# ──────────────────────────────────────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-header {
    background: linear-gradient(135deg, #0f2167 0%, #1a3a8f 60%, #1565c0 100%);
    color: white; padding: 24px 32px; border-radius: 12px; margin-bottom: 24px;
  }
  .main-header h1 { color: white !important; margin: 0; font-size: 1.9rem; font-weight: 700; }
  .main-header p  { color: #bbdefb !important; margin: 6px 0 0 0; font-size: 0.95rem; }

  .kpi-card {
    background: #ffffff; border: 1px solid #e3e8f0; border-radius: 10px;
    padding: 22px 14px; min-height: 118px; text-align: center;
    display: flex; flex-direction: column; justify-content: center; align-items: center;
    box-shadow: 0 2px 6px rgba(0,0,0,0.06); width: 100%;
  }
  .kpi-value  { font-size: clamp(1.35rem, 2vw, 2rem); line-height: 1.15;
    white-space: nowrap; font-weight: 700; color: #1a237e; font-variant-numeric: tabular-nums; }
  .kpi-label  { font-size: 0.82rem; color: #666; margin-top: 4px; letter-spacing: 0.4px; }
  .kpi-fraud  { color: #c62828; }
  .kpi-green  { color: #2e7d32; }
  .kpi-blue   { color: #1565c0; }
  .kpi-purple { color: #6a1b9a; }
  .kpi-orange { color: #e65100; }

  .section-hdr {
    border-left: 4px solid #1a237e; padding-left: 12px;
    margin: 22px 0 10px 0; font-size: 1.05rem; font-weight: 600; color: #1a237e;
  }
  .insight-box {
    background: #f0f4ff; border-left: 3px solid #1565c0;
    padding: 10px 14px; border-radius: 6px; margin: 8px 0;
    font-size: 0.88rem; color: #1a237e;
  }
  .fraud-result {
    background: linear-gradient(135deg, #ffebee 0%, #fce4ec 100%);
    border: 2px solid #c62828; border-radius: 10px;
    padding: 20px 24px; margin: 10px 0;
  }
  .genuine-result {
    background: linear-gradient(135deg, #e8f5e9 0%, #f1f8e9 100%);
    border: 2px solid #2e7d32; border-radius: 10px;
    padding: 20px 24px; margin: 10px 0;
  }
  .warn-box {
    background: #fff8e1; border-left: 4px solid #f9a825;
    padding: 10px 14px; border-radius: 4px; margin: 8px 0; font-size: 0.88rem;
  }
  .info-note {
    background: #e3f2fd; border-left: 3px solid #1976d2;
    padding: 10px 14px; border-radius: 4px; margin: 8px 0; font-size: 0.85rem;
  }
  .risk-high   { color: #c62828; font-weight: 700; }
  .risk-medium { color: #e65100; font-weight: 700; }
  .risk-low    { color: #2e7d32; font-weight: 700; }

  div[data-testid="stMetric"] {
    background: #f8f9fb; border-radius: 8px; padding: 8px 10px;
    min-width: 0; overflow: hidden;
  }
  div[data-testid="stMetricLabel"] { font-size: 0.82rem !important; }
  div[data-testid="stMetricValue"] {
    font-size: clamp(1rem, 1.35vw, 1.35rem) !important;
    line-height: 1.2 !important; white-space: normal !important;
    overflow-wrap: anywhere; word-break: break-word;
  }
  /* High-contrast text and surfaces: prevent dark text on dark backgrounds. */
  .stApp, [data-testid="stAppViewContainer"] { background: #f5f7fb !important; color: #172033 !important; }
  [data-testid="stHeader"] { background: rgba(245,247,251,.96) !important; }
  [data-testid="stSidebar"], [data-testid="stSidebar"] > div { background: #eaf0fa !important; }
  .stApp p, .stApp li, .stApp label, .stApp span, .stApp div,
  [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
  [data-testid="stCaptionContainer"] { color: #172033; }
  .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5 { color: #142653 !important; }
  [data-testid="stDataFrame"], [data-testid="stTable"] { background: #ffffff !important; }
  [data-testid="stDataFrame"] *, [data-testid="stTable"] * { color: #172033 !important; }
  .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"],
  .stMultiSelect div[data-baseweb="select"], .stTextArea textarea {
    background: #ffffff !important; color: #172033 !important;
  }
  .stTabs [data-baseweb="tab"] { color: #24324b !important; }
  .stTabs [aria-selected="true"] { color: #0d47a1 !important; }
  .stAlert, .stExpander, [data-testid="stMetric"] { color: #172033 !important; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Data / Model loaders (cached)
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_cleaned():
    if os.path.exists(CLEANED_PATH):
        return pd.read_csv(CLEANED_PATH)
    return None

@st.cache_data(show_spinner=False)
def load_raw():
    if os.path.exists(DATA_RAW_PATH):
        return pd.read_csv(DATA_RAW_PATH)
    return None

@st.cache_resource(show_spinner="Loading model...")
def load_artefacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH)):
        return None, None, {}, {}
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(PREPROCESSOR_PATH, "rb") as f:
        prep = pickle.load(f)
    meta      = json.load(open(META_PATH)) if os.path.exists(META_PATH) else {}
    feat_meta = json.load(open(FEATURE_META_PATH)) if os.path.exists(FEATURE_META_PATH) else {}
    return model, prep, meta, feat_meta


def get_threshold():
    _, _, meta, _ = load_artefacts()
    return float(meta.get("threshold", 0.48))


def models_ready():
    return os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar navigation
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Fraud Detection")
    st.markdown("---")
    page = st.radio(
        "Navigate to",
        options=[
            "🏠 Executive Overview",
            "🕵️ Fraud Pattern Analysis",
            "📐 Statistical Analysis",
            "🤖 Model Performance",
            "🔮 Manual Detection",
            "📂 Batch Detection",
        ],
        index=0,
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#888; line-height:1.6'>
    <b>Dataset:</b> Synthetic · 9,000 records<br>
    <b>Fraud records:</b> 113 (1.26%)<br>
    <b>Model:</b> Random Forest<br>
    <b>Currency:</b> INR (Indian Rupee)<br>
    <b>Note:</b> Educational demo only.
    </div>
    """, unsafe_allow_html=True)

    if models_ready():
        st.markdown("""<div style='background:#e8f5e9;border-radius:6px;padding:8px;font-size:0.78rem;color:#2e7d32;margin-top:8px'>
        ✅ Model loaded & ready</div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div style='background:#ffebee;border-radius:6px;padding:8px;font-size:0.78rem;color:#c62828;margin-top:8px'>
        ❌ Run: python train_model.py</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD 1 — EXECUTIVE OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Executive Overview":
    st.markdown("""
    <div class='main-header'>
        <h1>🔍 Financial Fraud Detection</h1>
        <p>Random Forest Classifier &nbsp;·&nbsp; Synthetic Dataset (9,000 Records) &nbsp;·&nbsp;
           Educational Demonstration</p>
    </div>""", unsafe_allow_html=True)

    df = load_cleaned()
    raw_df = load_raw()

    if df is None:
        st.error("Cleaned data not found. Run `python train_model.py` first.")
        st.stop()

    n_total   = len(df)
    n_fraud   = int(df["is_fraud"].sum())
    n_genuine = n_total - n_fraud
    total_amt = df["transaction_amount"].sum()
    avg_amt   = df["transaction_amount"].mean()
    fraud_rate = n_fraud / n_total * 100

    # KPI Row
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-blue'>{n_total:,}</div>
        <div class='kpi-label'>Total Transactions</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-green'>{n_genuine:,}</div>
        <div class='kpi-label'>Genuine ({100-fraud_rate:.1f}%)</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-fraud'>{n_fraud:,}</div>
        <div class='kpi-label'>Fraud ({fraud_rate:.1f}%)</div></div>""", unsafe_allow_html=True)
    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-orange'>{fraud_rate:.1f}%</div>
        <div class='kpi-label'>Fraud Rate</div></div>""", unsafe_allow_html=True)
    with c5:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-purple'>₹{total_amt/1e6:.1f}M</div>
        <div class='kpi-label'>Total Transaction Amount</div></div>""", unsafe_allow_html=True)
    with c6:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-blue'>₹{avg_amt:,.0f}</div>
        <div class='kpi-label'>Avg Transaction Amount</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1: Donut + Amount Distribution
    r1c1, r1c2 = st.columns([1, 2])
    with r1c1:
        fig_donut = go.Figure(data=[go.Pie(
            labels=["Genuine", "Fraudulent"],
            values=[n_genuine, n_fraud],
            hole=0.55,
            marker=dict(colors=["#2e7d32", "#c62828"]),
            textinfo="percent+label",
        )])
        fig_donut.update_layout(
            title={"text": "Transaction Class Distribution", "font": {"size": 14}},
            height=300, margin=dict(t=40, b=0, l=0, r=0),
            showlegend=True,
            annotations=[dict(text=f"{n_fraud}<br>Fraud", x=0.5, y=0.5,
                              font_size=12, showarrow=False)]
        )
        st.plotly_chart(fig_donut, use_container_width=True)
        st.markdown("""<div class='insight-box'>
        <b>Key Insight:</b> The dataset is highly imbalanced — only 1.26% of transactions are fraudulent.
        This is realistic for financial fraud systems and requires special handling (class_weight='balanced').
        </div>""", unsafe_allow_html=True)

    with r1c2:
        fig_hist = px.histogram(df, x="transaction_amount", color="is_fraud",
                                 color_discrete_map={0: "#1565c0", 1: "#c62828"},
                                 labels={"is_fraud": "Class", "transaction_amount": "Transaction Amount (INR)"},
                                 nbins=50, barmode="overlay", opacity=0.75)
        fig_hist.update_layout(
            title="Transaction Amount Distribution (Genuine vs Fraud)",
            height=300, legend_title="0=Genuine, 1=Fraud",
            margin=dict(t=40, b=40, l=40, r=20)
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        st.markdown("""<div class='insight-box'>
        <b>Observation:</b> Fraud transactions have higher amounts on average (₹3,204 vs ₹663 for genuine).
        High-value transactions are a key fraud signal in this dataset.
        </div>""", unsafe_allow_html=True)

    # Row 2: Country fraud + Payment method
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        country_data = df.groupby("country").agg(
            Total=("is_fraud", "count"),
            Fraud=("is_fraud", "sum")
        ).reset_index()
        country_data["Genuine"] = country_data["Total"] - country_data["Fraud"]
        country_data["FraudRate"] = country_data["Fraud"] / country_data["Total"] * 100

        fig_country = px.bar(country_data, x="country", y=["Genuine", "Fraud"],
                             barmode="stack",
                             color_discrete_map={"Genuine": "#1565c0", "Fraud": "#c62828"},
                             labels={"value": "Transactions", "country": "Country"})
        fig_country.update_layout(title="Transactions by Country (Genuine vs Fraud)",
                                   height=320, margin=dict(t=40, b=40, l=40, r=20))
        st.plotly_chart(fig_country, use_container_width=True)
        st.markdown("""<div class='insight-box'>
        <b>Observation:</b> India has the highest transaction count overall. Fraud is proportionally
        distributed across countries reflecting the synthetic nature of the dataset.
        </div>""", unsafe_allow_html=True)

    with r2c2:
        pm_data = df.groupby("payment_method").agg(
            Total=("is_fraud", "count"),
            Fraud=("is_fraud", "sum")
        ).reset_index()
        pm_data["Genuine"] = pm_data["Total"] - pm_data["Fraud"]

        fig_pm = px.bar(pm_data, x="payment_method", y=["Genuine", "Fraud"],
                        barmode="group",
                        color_discrete_map={"Genuine": "#1565c0", "Fraud": "#c62828"},
                        labels={"value": "Transactions", "payment_method": "Payment Method"})
        fig_pm.update_layout(title="Transaction Count by Payment Method",
                              height=320, margin=dict(t=40, b=40, l=40, r=20))
        st.plotly_chart(fig_pm, use_container_width=True)
        st.markdown("""<div class='insight-box'>
        <b>Observation:</b> Credit card transactions have the highest fraud count (absolute), 
        while wallet transactions have the lowest — partly due to lower transaction volumes.
        </div>""", unsafe_allow_html=True)

    # Row 3: Fraud trend over time
    if "transaction_datetime" in df.columns or "transaction_month" in df.columns:
        st.markdown("<div class='section-hdr'>Fraud Trend Over Time</div>", unsafe_allow_html=True)
        if "transaction_month" in df.columns:
            month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                           7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
            monthly = df.groupby("transaction_month").agg(
                Total=("is_fraud","count"),
                Fraud=("is_fraud","sum")
            ).reset_index()
            monthly["Month"] = monthly["transaction_month"].map(month_names)
            monthly["FraudRate"] = monthly["Fraud"] / monthly["Total"] * 100

            fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
            fig_trend.add_trace(go.Bar(x=monthly["Month"], y=monthly["Total"],
                                       name="Total Transactions", marker_color="#bbdefb"), secondary_y=False)
            fig_trend.add_trace(go.Scatter(x=monthly["Month"], y=monthly["Fraud"],
                                           name="Fraud Count", mode="lines+markers",
                                           line=dict(color="#c62828", width=2)), secondary_y=False)
            fig_trend.update_layout(title="Monthly Transaction Volume & Fraud Count",
                                     height=320, margin=dict(t=40, b=40, l=40, r=40))
            st.plotly_chart(fig_trend, use_container_width=True)

    # Dataset info
    st.markdown("---")
    st.markdown("<div class='section-hdr'>Dataset & System Information</div>", unsafe_allow_html=True)
    col_info, col_pipeline = st.columns(2)
    with col_info:
        info_df = pd.DataFrame({
            "Property": ["Dataset Type", "Total Records", "Genuine Transactions", "Fraud Transactions",
                         "Fraud Rate", "Features Used", "Target Variable", "Currency"],
            "Value": ["Synthetic (Educational)", f"{n_total:,}", f"{n_genuine:,}", f"{n_fraud}",
                      f"{fraud_rate:.2f}%", "13 features (excl. transaction_id)", "is_fraud (0=Genuine, 1=Fraud)", "INR (Indian Rupee)"]
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)

    with col_pipeline:
        status_checks = {
            "Raw Dataset (CSV)":    os.path.exists(DATA_RAW_PATH),
            "Cleaned Dataset":      os.path.exists(CLEANED_PATH),
            "Preprocessor":         os.path.exists(PREPROCESSOR_PATH),
            "Random Forest Model":  os.path.exists(MODEL_PATH),
            "Model Metadata":       os.path.exists(META_PATH),
            "Feature Metadata":     os.path.exists(FEATURE_META_PATH),
        }
        for item, exists in status_checks.items():
            icon = "✅" if exists else "❌"
            st.markdown(f"{icon} {item}")
        if not all(status_checks.values()):
            st.info("Run: `python train_model.py` to generate missing artefacts.")

    with st.expander("📋 Dataset Preview (first 10 rows)"):
        st.dataframe(df.head(10), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD 2 — FRAUD PATTERN ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🕵️ Fraud Pattern Analysis":
    st.markdown("""
    <div class='main-header'>
        <h1>🕵️ Fraud Pattern Analysis</h1>
        <p>Interactive exploration of fraud patterns across transaction dimensions</p>
    </div>""", unsafe_allow_html=True)

    df = load_cleaned()
    if df is None:
        st.error("Cleaned data not found. Run `python train_model.py` first."); st.stop()

    # Filters
    with st.expander("🔽 Interactive Filters", expanded=False):
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            sel_countries = st.multiselect("Country", df["country"].unique().tolist(),
                                            default=df["country"].unique().tolist())
        with fc2:
            sel_pm = st.multiselect("Payment Method", df["payment_method"].unique().tolist(),
                                     default=df["payment_method"].unique().tolist())
        with fc3:
            sel_mc = st.multiselect("Merchant Category", df["merchant_category"].unique().tolist(),
                                     default=df["merchant_category"].unique().tolist())
        with fc4:
            sel_dt = st.multiselect("Device Type", df["device_type"].unique().tolist(),
                                     default=df["device_type"].unique().tolist())

    # Apply filters
    mask = (df["country"].isin(sel_countries) &
            df["payment_method"].isin(sel_pm) &
            df["merchant_category"].isin(sel_mc) &
            df["device_type"].isin(sel_dt))
    dff = df[mask]

    n_f = dff["is_fraud"].sum()
    n_t = len(dff)
    st.markdown(f"**Filtered:** {n_t:,} transactions · {n_f} fraud ({n_f/n_t*100:.2f}%)")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "By Category", "By Time & Hour", "Domestic vs International",
        "Risk Heatmap", "Fraud Risk Map"
    ])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            cat_fraud = dff.groupby("merchant_category")["is_fraud"].agg(["sum","count"]).reset_index()
            cat_fraud.columns = ["Merchant Category", "Fraud Count", "Total"]
            cat_fraud["Fraud Rate (%)"] = (cat_fraud["Fraud Count"] / cat_fraud["Total"] * 100).round(2)
            cat_fraud = cat_fraud.sort_values("Fraud Rate (%)", ascending=False)
            fig = px.bar(cat_fraud, x="Merchant Category", y="Fraud Rate (%)",
                         color="Fraud Rate (%)", color_continuous_scale="Reds",
                         text="Fraud Count",
                         labels={"Fraud Rate (%)": "Fraud Rate (%)"})
            fig.update_layout(title="Fraud Rate by Merchant Category", height=320,
                               margin=dict(t=40,b=60,l=40,r=20))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("""<div class='insight-box'>
            <b>Observation:</b> Travel and health categories show elevated fraud rates,
            consistent with high-value transactions in these categories.
            </div>""", unsafe_allow_html=True)

        with c2:
            pm_fraud = dff.groupby("payment_method")["is_fraud"].agg(["sum","count"]).reset_index()
            pm_fraud.columns = ["Payment Method", "Fraud Count", "Total"]
            pm_fraud["Fraud Rate (%)"] = (pm_fraud["Fraud Count"] / pm_fraud["Total"] * 100).round(2)
            pm_fraud = pm_fraud.sort_values("Fraud Rate (%)", ascending=False)
            fig2 = px.bar(pm_fraud, x="Payment Method", y="Fraud Rate (%)",
                          color="Fraud Rate (%)", color_continuous_scale="Oranges",
                          text="Fraud Count")
            fig2.update_layout(title="Fraud Rate by Payment Method", height=320,
                                margin=dict(t=40,b=60,l=40,r=20))
            st.plotly_chart(fig2, use_container_width=True)
            st.markdown("""<div class='insight-box'>
            <b>Observation:</b> Credit cards show the highest fraud rate, reflecting
            their high transaction values and international usability.
            </div>""", unsafe_allow_html=True)

        c3, c4 = st.columns(2)
        with c3:
            dev_fraud = dff.groupby("device_type")["is_fraud"].agg(["sum","count"]).reset_index()
            dev_fraud.columns = ["Device", "Fraud", "Total"]
            dev_fraud["Rate"] = dev_fraud["Fraud"] / dev_fraud["Total"] * 100
            fig3 = px.pie(dev_fraud, names="Device", values="Fraud",
                          color_discrete_sequence=["#1565c0","#c62828","#f9a825"],
                          hole=0.4)
            fig3.update_layout(title="Fraud Distribution by Device Type", height=300,
                                margin=dict(t=40,b=0,l=0,r=0))
            st.plotly_chart(fig3, use_container_width=True)

        with c4:
            ctry_fraud = dff.groupby("country")["is_fraud"].agg(["sum","count"]).reset_index()
            ctry_fraud.columns = ["Country", "Fraud Count", "Total"]
            ctry_fraud["Fraud Rate (%)"] = (ctry_fraud["Fraud Count"] / ctry_fraud["Total"] * 100).round(2)
            ctry_fraud = ctry_fraud.sort_values("Fraud Count", ascending=True)
            fig4 = px.bar(ctry_fraud, y="Country", x="Fraud Count", orientation="h",
                          color="Fraud Rate (%)", color_continuous_scale="RdYlGn_r",
                          text="Fraud Count")
            fig4.update_layout(title="Fraud Count by Country", height=300,
                                margin=dict(t=40,b=40,l=80,r=20))
            st.plotly_chart(fig4, use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            hour_data = dff.groupby("transaction_hour")["is_fraud"].agg(["sum","count"]).reset_index()
            hour_data.columns = ["Hour", "Fraud", "Total"]
            hour_data["Genuine"] = hour_data["Total"] - hour_data["Fraud"]
            hour_data["FraudRate"] = hour_data["Fraud"] / hour_data["Total"] * 100

            fig_hr = make_subplots(specs=[[{"secondary_y": True}]])
            fig_hr.add_trace(go.Bar(x=hour_data["Hour"], y=hour_data["Total"],
                                    name="Total", marker_color="#bbdefb", opacity=0.7), secondary_y=False)
            fig_hr.add_trace(go.Scatter(x=hour_data["Hour"], y=hour_data["FraudRate"],
                                        name="Fraud Rate %", mode="lines+markers",
                                        line=dict(color="#c62828", width=2)), secondary_y=True)
            fig_hr.update_layout(title="Fraud by Transaction Hour (0=midnight, 12=noon)",
                                  height=320, margin=dict(t=40,b=40,l=40,r=40))
            fig_hr.update_yaxes(title_text="Transaction Count", secondary_y=False)
            fig_hr.update_yaxes(title_text="Fraud Rate (%)", secondary_y=True)
            st.plotly_chart(fig_hr, use_container_width=True)
            st.markdown("""<div class='insight-box'>
            <b>Observation:</b> Fraud peaks significantly between midnight and 5 AM and again
            at late night (10-11 PM). Normal transactions peak around business hours (9 AM - 6 PM).
            Unusual transaction hours are a strong fraud signal.
            </div>""", unsafe_allow_html=True)

        with c2:
            if "transaction_weekday" in dff.columns:
                day_names = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
                wd_data = dff.groupby("transaction_weekday")["is_fraud"].agg(["sum","count"]).reset_index()
                wd_data["Day"] = wd_data["transaction_weekday"].map(day_names)
                wd_data.columns = ["Weekday","Fraud","Total","Day"]
                wd_data["FraudRate"] = wd_data["Fraud"] / wd_data["Total"] * 100
                fig_wd = px.bar(wd_data, x="Day", y="FraudRate",
                                color="FraudRate", color_continuous_scale="Reds",
                                text=wd_data["FraudRate"].round(1),
                                labels={"FraudRate":"Fraud Rate (%)"})
                fig_wd.update_layout(title="Fraud Rate by Day of Week", height=320,
                                      margin=dict(t=40,b=40,l=40,r=20))
                st.plotly_chart(fig_wd, use_container_width=True)

        # Failed attempts vs fraud
        c3, c4 = st.columns(2)
        with c3:
            fa_data = dff.groupby("failed_attempts")["is_fraud"].agg(["sum","count"]).reset_index()
            fa_data.columns = ["Failed Attempts","Fraud","Total"]
            fa_data["FraudRate"] = fa_data["Fraud"] / fa_data["Total"] * 100
            fig_fa = px.bar(fa_data, x="Failed Attempts", y="FraudRate",
                            color="FraudRate", color_continuous_scale="Reds",
                            text=fa_data["FraudRate"].round(1),
                            labels={"FraudRate":"Fraud Rate (%)"})
            fig_fa.update_layout(title="Fraud Rate by Failed Attempts", height=300,
                                  margin=dict(t=40,b=40,l=40,r=20))
            st.plotly_chart(fig_fa, use_container_width=True)
            st.markdown("""<div class='insight-box'>
            <b>Observation:</b> Fraud rate increases sharply with failed login attempts —
            3+ failed attempts indicate potential brute-force account compromise.
            </div>""", unsafe_allow_html=True)

        with c4:
            # Transactions in 24h vs fraud rate
            txn24_bins = pd.cut(dff["transactions_last_24h"], bins=[0,1,2,3,5,10,20,50],
                                labels=["1","2","3","4-5","6-10","11-20","21+"])
            dff2 = dff.copy(); dff2["txn_bin"] = txn24_bins
            txn_grp = dff2.groupby("txn_bin", observed=True)["is_fraud"].agg(["sum","count"]).reset_index()
            txn_grp.columns = ["Txn/24h","Fraud","Total"]
            txn_grp["FraudRate"] = txn_grp["Fraud"] / txn_grp["Total"] * 100
            fig_t24 = px.bar(txn_grp, x="Txn/24h", y="FraudRate",
                             color="FraudRate", color_continuous_scale="Oranges",
                             text=txn_grp["FraudRate"].round(1))
            fig_t24.update_layout(title="Fraud Rate by Transactions in Last 24h (Velocity)", height=300,
                                   margin=dict(t=40,b=40,l=40,r=20))
            st.plotly_chart(fig_t24, use_container_width=True)
            st.markdown("""<div class='insight-box'>
            <b>Observation:</b> High transaction velocity (many transactions in 24h) is a
            strong fraud indicator — velocity checks are standard in fraud detection systems.
            </div>""", unsafe_allow_html=True)

    with tab3:
        intl = dff.groupby(["international_transaction","is_fraud"]).size().reset_index(name="count")
        intl["Category"] = intl["international_transaction"].map({0:"Domestic",1:"International"})
        intl["Class"]    = intl["is_fraud"].map({0:"Genuine",1:"Fraud"})
        fig_intl = px.bar(intl, x="Category", y="count", color="Class", barmode="group",
                          color_discrete_map={"Genuine":"#1565c0","Fraud":"#c62828"},
                          text="count")
        fig_intl.update_layout(title="Domestic vs International Transactions by Class",
                                height=350, margin=dict(t=40,b=40,l=40,r=20))
        st.plotly_chart(fig_intl, use_container_width=True)
        st.markdown("""<div class='insight-box'>
        <b>Observation:</b> 76.1% of fraud transactions are international (vs ~50% for genuine).
        International transactions are ~2.5x more likely to be fraudulent in this dataset.
        This is consistent with real-world cross-border fraud patterns.
        </div>""", unsafe_allow_html=True)

        # Distance from home
        fig_dist = px.box(dff, x="is_fraud", y="distance_from_home_km",
                          color="is_fraud",
                          color_discrete_map={0:"#1565c0",1:"#c62828"},
                          labels={"is_fraud":"0=Genuine / 1=Fraud", "distance_from_home_km":"Distance (km)"})
        fig_dist.update_layout(title="Distance from Home: Genuine vs Fraud (Box Plot)",
                                height=350, margin=dict(t=40,b=40,l=40,r=20))
        st.plotly_chart(fig_dist, use_container_width=True)
        st.markdown("""<div class='insight-box'>
        <b>Observation:</b> Fraud transactions occur much farther from the account holder's home
        (median ~700km vs ~8km for genuine). Distance is a strong fraud predictor.
        </div>""", unsafe_allow_html=True)

    with tab4:
        # Country × Merchant heatmap
        hm_data = dff.groupby(["country","merchant_category"])["is_fraud"].agg(
            ["sum","count"]).reset_index()
        hm_data.columns = ["Country","Merchant","Fraud","Total"]
        hm_data["FraudRate"] = (hm_data["Fraud"] / hm_data["Total"] * 100).round(1)
        hm_pivot = hm_data.pivot_table(values="FraudRate",
                                        index="Country",
                                        columns="Merchant",
                                        fill_value=0)
        fig_hm = px.imshow(hm_pivot,
                            color_continuous_scale="Reds",
                            aspect="auto",
                            text_auto=True)
        fig_hm.update_layout(title="Fraud Rate Heatmap: Country x Merchant Category (%)",
                              height=350, margin=dict(t=40,b=60,l=80,r=20))
        st.plotly_chart(fig_hm, use_container_width=True)
        st.markdown("""<div class='insight-box'>
        <b>Observation:</b> High-risk combinations (red cells) indicate country-merchant pairs
        with elevated fraud rates. These combinations can trigger enhanced fraud screening.
        </div>""", unsafe_allow_html=True)

    with tab5:
        st.markdown("<div class='section-hdr'>Fraud Risk Map — Country-wise Analysis</div>",
                    unsafe_allow_html=True)
        country_risk = dff.groupby("country").agg(
            Total=("is_fraud","count"),
            Fraud=("is_fraud","sum"),
            AvgAmount=("transaction_amount","mean")
        ).reset_index()
        country_risk["FraudRate"] = country_risk["Fraud"] / country_risk["Total"] * 100
        country_risk["FraudAmount"] = dff[dff["is_fraud"]==1].groupby("country")["transaction_amount"].sum().reset_index()["transaction_amount"] if len(dff[dff["is_fraud"]==1]) > 0 else 0

        fig_risk = px.scatter(country_risk,
                               x="FraudRate", y="Fraud",
                               size="Total", color="FraudRate",
                               text="country",
                               color_continuous_scale="Reds",
                               labels={"FraudRate":"Fraud Rate (%)", "Fraud":"Fraud Count"})
        fig_risk.update_traces(textposition="top center")
        fig_risk.update_layout(title="Country Risk Matrix: Fraud Rate vs Fraud Count",
                                height=400, margin=dict(t=40,b=40,l=40,r=20))
        st.plotly_chart(fig_risk, use_container_width=True)

        st.dataframe(country_risk[["country","Total","Fraud","FraudRate","AvgAmount"
                                    ]].rename(columns={"country":"Country",
                                                       "FraudRate":"Fraud Rate (%)",
                                                       "AvgAmount":"Avg Amount (INR)"}
                                              ).round(2),
                     use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD 3 — STATISTICAL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📐 Statistical Analysis":
    st.markdown("""
    <div class='main-header'>
        <h1>📐 Complete Statistical Analysis</h1>
        <p>Descriptive statistics, distributions, quartiles, outliers, and correlations</p>
    </div>""", unsafe_allow_html=True)

    df = load_cleaned()
    if df is None:
        st.error("Cleaned data not found. Run `python train_model.py` first."); st.stop()
    st.warning("Dataset note: the cleaning pipeline intentionally amplifies selected feature patterns in rows already labelled as fraud. These hypothesis-test results describe this augmented synthetic dataset; they are not evidence that the same patterns occur in real banking data.")

    NUM_COLS = ["transaction_amount","transactions_last_24h","distance_from_home_km",
                "international_transaction","failed_attempts","account_age_days","transaction_hour"]
    NUM_DISPLAY = {
        "transaction_amount":        "Transaction Amount",
        "transactions_last_24h":     "Transactions/24h",
        "distance_from_home_km":     "Distance from Home (km)",
        "international_transaction": "International Txn",
        "failed_attempts":           "Failed Attempts",
        "account_age_days":          "Account Age (days)",
        "transaction_hour":          "Transaction Hour",
    }

    fraud_df   = df[df["is_fraud"]==1]
    genuine_df = df[df["is_fraud"]==0]

    tab_desc, tab_dist, tab_qout, tab_corr, tab_comp, tab_hyp = st.tabs([
        "A. Descriptive Stats", "B. Distributions", "C. Quartiles & Outliers",
        "D. Correlation", "E. Fraud vs Genuine", "F. Hypothesis Tests"
    ])

    # A. Descriptive Statistics — show all applicable values and visualizations together
    with tab_desc:
        st.markdown("<div class='section-hdr'>Descriptive Statistics</div>",
                    unsafe_allow_html=True)
        st.caption("Select a dataset column to view all applicable descriptive statistics and their visualizations together.")

        feature_labels = {
            "transaction_datetime": "Transaction Date & Time",
            "transaction_amount": "Transaction Amount",
            "merchant_category": "Merchant Category",
            "payment_method": "Payment Method",
            "country": "Country",
            "device_type": "Device Type",
            "transactions_last_24h": "Transactions in Last 24 Hours",
            "distance_from_home_km": "Distance from Home (km)",
            "international_transaction": "International Transaction",
            "failed_attempts": "Failed Attempts",
            "account_age_days": "Account Age (days)",
            "transaction_hour": "Transaction Hour",
            "transaction_weekday": "Transaction Weekday",
            "transaction_month": "Transaction Month",
        }
        available_features = [c for c in feature_labels if c in df.columns]
        selected_col = st.selectbox(
            "Select dataset column",
            available_features,
            format_func=lambda c: feature_labels[c],
            key="descriptive_column_dropdown"
        )

        is_datetime = selected_col == "transaction_datetime" or pd.api.types.is_datetime64_any_dtype(df[selected_col])
        is_numeric = pd.api.types.is_numeric_dtype(df[selected_col]) and not is_datetime
        raw_series = df[selected_col]
        missing_count = int(raw_series.isna().sum())
        working = df[[selected_col, "is_fraud"]].copy()
        if is_datetime:
            working[selected_col] = pd.to_datetime(working[selected_col], errors="coerce")
        elif is_numeric:
            working[selected_col] = pd.to_numeric(working[selected_col], errors="coerce")
        working = working.dropna(subset=[selected_col])
        class_labels = {0: "Genuine", 1: "Fraud"}

        def show_stat_cards(items, columns=4):
            for offset in range(0, len(items), columns):
                group = items[offset:offset + columns]
                cols = st.columns(columns)
                for col_box, (label, value) in zip(cols, group):
                    with col_box:
                        st.metric(label, value)

        if working.empty:
            st.info("No valid values are available for this column.")
        elif is_numeric:
            series = working[selected_col].dropna()
            mode_values = series.mode()
            mode_value = mode_values.iloc[0] if not mode_values.empty else np.nan
            q1, median, q3 = series.quantile([.25, .50, .75])
            mean_value = series.mean()
            std_value = series.std()
            stats = [
                ("Mean", f"{mean_value:,.2f}"),
                ("Median", f"{median:,.2f}"),
                ("Mode", f"{mode_value:,.2f}" if pd.notna(mode_value) else "N/A"),
                ("Minimum", f"{series.min():,.2f}"),
                ("Maximum", f"{series.max():,.2f}"),
                ("Range", f"{series.max()-series.min():,.2f}"),
                ("Variance", f"{series.var():,.2f}"),
                ("Standard Deviation", f"{std_value:,.2f}" if pd.notna(std_value) else "N/A"),
                ("Skewness", f"{series.skew():,.2f}" if pd.notna(series.skew()) else "N/A"),
                ("Kurtosis", f"{series.kurtosis():,.2f}" if pd.notna(series.kurtosis()) else "N/A"),
                ("First Quartile (Q1)", f"{q1:,.2f}"),
                ("Third Quartile (Q3)", f"{q3:,.2f}"),
                ("Missing Values", f"{missing_count:,}"),
                ("Valid Values", f"{len(series):,}"),
            ]
            show_stat_cards(stats, columns=4)

            st.markdown("#### Distribution with Mean, Median, Mode and Standard Deviation")
            fig_hist = px.histogram(
                working, x=selected_col, color="is_fraud", barmode="overlay", opacity=0.62,
                nbins=40, color_discrete_map={0:"#1565c0", 1:"#c62828"},
                labels={"is_fraud":"Transaction Class", selected_col:feature_labels[selected_col]},
                title=f"{feature_labels[selected_col]} — Distribution by Transaction Class"
            )
            fig_hist.add_vline(x=mean_value, line_dash="solid", line_color="#14804a",
                               annotation_text=f"Mean: {mean_value:.3f}", annotation_position="top")
            fig_hist.add_vline(x=median, line_dash="dash", line_color="#7b1fa2",
                               annotation_text=f"Median: {median:.3f}", annotation_position="bottom")
            if pd.notna(mode_value):
                fig_hist.add_vline(x=float(mode_value), line_dash="dot", line_color="#ef6c00",
                                   annotation_text=f"Mode: {mode_value:.3f}", annotation_position="top left")
            if pd.notna(std_value):
                fig_hist.add_vline(x=mean_value-std_value, line_dash="dashdot", line_color="#00838f",
                                   annotation_text="Mean − 1 SD", annotation_position="bottom left")
                fig_hist.add_vline(x=mean_value+std_value, line_dash="dashdot", line_color="#00838f",
                                   annotation_text="Mean + 1 SD", annotation_position="bottom right")
            fig_hist.update_layout(height=470, legend_title_text="Transaction Class")
            st.plotly_chart(fig_hist, use_container_width=True)
            st.caption("The histogram shows the distribution. Vertical markers identify the mean, median, mode, and one-standard-deviation boundaries.")

            st.markdown("#### Box Plot — Quartiles, Median, Range and Outliers")
            fig_box = px.box(
                working, x="is_fraud", y=selected_col, color="is_fraud", points="outliers",
                color_discrete_map={0:"#1565c0", 1:"#c62828"},
                labels={"is_fraud":"Transaction Class", selected_col:feature_labels[selected_col]},
                title=f"{feature_labels[selected_col]} — Box Plot by Transaction Class"
            )
            fig_box.update_layout(height=430, showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)
            st.caption("The box shows Q1 to Q3, the line inside is the median, whiskers show the spread, and individual points may indicate outliers.")
            st.caption("Variance and standard deviation quantify spread; skewness describes asymmetry; kurtosis describes tail weight. Their exact values are shown in the cards above.")

        elif is_datetime:
            series = working[selected_col].dropna()
            mode_values = series.mode()
            mode_value = mode_values.iloc[0] if not mode_values.empty else pd.NaT
            date_range = series.max() - series.min()
            stats = [
                ("Earliest Date/Time", series.min().strftime("%Y-%m-%d %H:%M:%S")),
                ("Latest Date/Time", series.max().strftime("%Y-%m-%d %H:%M:%S")),
                ("Mode", mode_value.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(mode_value) else "N/A"),
                ("Date Range", str(date_range)),
                ("Missing Values", f"{missing_count:,}"),
                ("Valid Values", f"{len(series):,}"),
            ]
            show_stat_cards(stats, columns=3)
            st.markdown("#### Transaction Frequency Over Time")
            date_freq = working.assign(Month=working[selected_col].dt.to_period("M").astype(str)).groupby(["Month", "is_fraud"]).size().reset_index(name="Transactions")
            date_freq["Transaction Class"] = date_freq["is_fraud"].map(class_labels)
            fig_date = px.bar(date_freq, x="Month", y="Transactions", color="Transaction Class",
                              barmode="group", color_discrete_map={"Genuine":"#1565c0", "Fraud":"#c62828"},
                              title="Monthly Transaction Frequency")
            fig_date.update_layout(height=430, xaxis_tickangle=-30)
            st.plotly_chart(fig_date, use_container_width=True)
            st.caption("Each bar shows the number of transactions in that month, separated into genuine and fraud-labelled records.")

        else:
            series = working[selected_col].astype(str)
            counts = series.value_counts()
            mode_value = counts.index[0] if not counts.empty else "N/A"
            mode_frequency = int(counts.iloc[0]) if not counts.empty else 0
            stats = [
                ("Mode", str(mode_value)),
                ("Mode Frequency", f"{mode_frequency:,}"),
                ("Unique Values", f"{series.nunique():,}"),
                ("Missing Values", f"{missing_count:,}"),
                ("Valid Values", f"{len(series):,}"),
            ]
            show_stat_cards(stats, columns=3)
            st.markdown("#### Category Frequency by Transaction Class")
            freq = working.assign(Category=working[selected_col].astype(str)).groupby(["Category", "is_fraud"]).size().reset_index(name="Transactions")
            freq["Transaction Class"] = freq["is_fraud"].map(class_labels)
            fig_cat = px.bar(freq, x="Category", y="Transactions", color="Transaction Class", barmode="group",
                             color_discrete_map={"Genuine":"#1565c0", "Fraud":"#c62828"},
                             title=f"{feature_labels[selected_col]} — Category Frequency")
            fig_cat.update_layout(height=450, xaxis_tickangle=-25)
            st.plotly_chart(fig_cat, use_container_width=True)
            st.caption("Bar height represents the number of records in each category. Compare genuine and fraud-labelled transaction counts.")

        st.caption("Statistics are calculated dynamically from the selected column in the loaded synthetic dataset. Missing values are excluded from calculations and counted separately. The transaction ID and fraud label are not offered as analysis columns.")

    # B. Distributions
    with tab_dist:
        sel_feat = st.selectbox("Select Feature for Distribution Analysis",
                                 [NUM_DISPLAY.get(c,c) for c in NUM_COLS],
                                 index=0)
        col_key = {v:k for k,v in NUM_DISPLAY.items()}[sel_feat]

        fig_hist = px.histogram(df, x=col_key, color="is_fraud",
                                 color_discrete_map={0:"#1565c0",1:"#c62828"},
                                 nbins=40, barmode="overlay", opacity=0.75,
                                 marginal="box",
                                 labels={"is_fraud":"0=Genuine, 1=Fraud", col_key: sel_feat})
        fig_hist.update_layout(title=f"Distribution of {sel_feat} by Class",
                                height=400, margin=dict(t=40,b=40,l=40,r=20))
        st.plotly_chart(fig_hist, use_container_width=True)

        # Stats for selected feature
        c1, c2 = st.columns(2)
        with c1:
            g_stats = genuine_df[col_key].describe()
            st.markdown("**Genuine Transactions:**")
            st.dataframe(g_stats.round(3).rename("Value"), use_container_width=True)
        with c2:
            f_stats = fraud_df[col_key].describe()
            st.markdown("**Fraud Transactions:**")
            st.dataframe(f_stats.round(3).rename("Value"), use_container_width=True)

        # Skewness insight
        sk = df[col_key].skew()
        kt = df[col_key].kurt()
        st.markdown(f"""<div class='insight-box'>
        <b>{sel_feat}</b> — Skewness: {sk:.3f} | Kurtosis: {kt:.3f}<br>
        {'Right-skewed distribution: more low-value transactions with rare high values.' if sk > 0.5 else
         'Left-skewed distribution: more high values with rare low ones.' if sk < -0.5 else
         'Approximately symmetric distribution.'}
        High kurtosis ({kt:.1f}) indicates {'heavy tails with more outliers than normal.' if kt > 1 else 'lighter tails, fewer extreme outliers.'}
        </div>""", unsafe_allow_html=True)

    # C. Quartiles & Outliers
    with tab_qout:
        st.markdown("<div class='section-hdr'>Quartile Analysis & Outlier Detection</div>",
                    unsafe_allow_html=True)

        qout_rows = []
        for col in NUM_COLS:
            q1   = df[col].quantile(0.25)
            q2   = df[col].quantile(0.50)
            q3   = df[col].quantile(0.75)
            iqr  = q3 - q1
            lb   = q1 - 1.5 * iqr
            ub   = q3 + 1.5 * iqr
            n_out = int(((df[col] < lb) | (df[col] > ub)).sum())
            pct_out = n_out / len(df) * 100
            qout_rows.append({
                "Feature": NUM_DISPLAY.get(col, col),
                "Q1 (25th)": round(q1, 3),
                "Q2 Median": round(q2, 3),
                "Q3 (75th)": round(q3, 3),
                "IQR": round(iqr, 3),
                "Lower Fence": round(lb, 3),
                "Upper Fence": round(ub, 3),
                "Outlier Count": n_out,
                "Outlier %": round(pct_out, 2),
            })
        qout_df = pd.DataFrame(qout_rows)
        st.dataframe(qout_df, use_container_width=True, hide_index=True)

        st.markdown("""<div class='insight-box'>
        <b>IQR Method:</b> Outliers are values below Q1 - 1.5×IQR or above Q3 + 1.5×IQR.
        An outlier is an unusual value, not automatically a fraudulent transaction.
        </div>""", unsafe_allow_html=True)

        # Box plots
        sel_box = st.selectbox("Select feature for box plot comparison",
                                [NUM_DISPLAY.get(c,c) for c in NUM_COLS], key="box_sel", index=0)
        col_key = {v:k for k,v in NUM_DISPLAY.items()}[sel_box]
        fig_box = px.box(df, x="is_fraud", y=col_key, color="is_fraud",
                          color_discrete_map={0:"#1565c0",1:"#c62828"},
                          labels={"is_fraud":"0=Genuine / 1=Fraud", col_key: sel_box},
                          points="outliers")
        fig_box.update_layout(title=f"Box Plot: {sel_box} — Genuine vs Fraud",
                               height=350, margin=dict(t=40,b=40,l=40,r=20))
        st.plotly_chart(fig_box, use_container_width=True)

    # D. Correlation
    with tab_corr:
        st.markdown("<div class='section-hdr'>Pearson Correlation Matrix</div>", unsafe_allow_html=True)
        corr_cols  = NUM_COLS + ["is_fraud"]
        corr_matrix = df[corr_cols].corr()
        corr_matrix.columns = [NUM_DISPLAY.get(c,c) for c in corr_matrix.columns]
        corr_matrix.index   = [NUM_DISPLAY.get(c,c) for c in corr_matrix.index]

        fig_corr = px.imshow(corr_matrix, color_continuous_scale="RdBu_r",
                             zmin=-1, zmax=1, text_auto=True, aspect="auto")
        fig_corr.update_layout(title="Pearson Correlation Heatmap (Numerical Features)",
                                height=500, margin=dict(t=40,b=40,l=80,r=40))
        st.plotly_chart(fig_corr, use_container_width=True)

        # Correlation with is_fraud
        st.markdown("<div class='section-hdr'>Feature Correlation with Fraud Label</div>",
                    unsafe_allow_html=True)
        fraud_corr = df[NUM_COLS+["is_fraud"]].corr()["is_fraud"].drop("is_fraud").sort_values(key=abs, ascending=False)
        fraud_corr_df = pd.DataFrame({
            "Feature": [NUM_DISPLAY.get(c,c) for c in fraud_corr.index],
            "Pearson Correlation with is_fraud": fraud_corr.values.round(4),
            "Strength": [
                "Strong" if abs(v) > 0.3 else "Moderate" if abs(v) > 0.1 else "Weak"
                for v in fraud_corr.values
            ]
        })
        st.dataframe(fraud_corr_df, use_container_width=True, hide_index=True)
        st.markdown("""<div class='insight-box'>
        <b>How to interpret:</b> Correlation measures linear association with the fraud label.
        It does not prove causation, and weak linear correlation does not rule out useful non-linear patterns.
        </div>""", unsafe_allow_html=True)

    # E. Fraud vs Genuine Comparison
    with tab_comp:
        st.markdown("<div class='section-hdr'>Fraud vs Genuine — Statistical Comparison</div>",
                    unsafe_allow_html=True)
        comp_rows = []
        for col in NUM_COLS:
            g_mean  = genuine_df[col].mean()
            f_mean  = fraud_df[col].mean()
            g_med   = genuine_df[col].median()
            f_med   = fraud_df[col].median()
            g_std   = genuine_df[col].std()
            f_std   = fraud_df[col].std()
            comp_rows.append({
                "Feature":           NUM_DISPLAY.get(col, col),
                "Genuine Mean":      round(g_mean, 2),
                "Fraud Mean":        round(f_mean, 2),
                "Mean Difference":   round(f_mean - g_mean, 2),
                "Genuine Median":    round(g_med, 2),
                "Fraud Median":      round(f_med, 2),
                "Genuine Std Dev":   round(g_std, 2),
                "Fraud Std Dev":     round(f_std, 2),
                "Ratio (F/G)":       round(f_mean/g_mean, 3) if g_mean != 0 else "N/A"
            })
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Side-by-side mean comparison bar chart
        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="Genuine",
                                  x=comp_df["Feature"], y=comp_df["Genuine Mean"],
                                  marker_color="#1565c0"))
        fig_cmp.add_trace(go.Bar(name="Fraud",
                                  x=comp_df["Feature"], y=comp_df["Fraud Mean"],
                                  marker_color="#c62828"))
        fig_cmp.update_layout(barmode="group",
                               title="Mean Feature Values: Genuine vs Fraud",
                               height=380, margin=dict(t=40,b=80,l=40,r=20),
                               xaxis_tickangle=-30)
        st.plotly_chart(fig_cmp, use_container_width=True)
        st.markdown("""<div class='insight-box'>
        <b>How to read this comparison:</b> Compare the genuine and fraud means, medians and spread for each feature.
        A difference in this synthetic dataset does not prove that the feature causes fraud or guarantees a model prediction.
        The Random Forest performance is evaluated separately on the held-out test set.
        </div>""", unsafe_allow_html=True)

    # F. Hypothesis testing — only the two requested tests
    with tab_hyp:
        from scipy import stats as scipy_stats
        st.markdown("<div class='section-hdr'>Hypothesis Tests — Welch T-Test and Chi-Square Only</div>", unsafe_allow_html=True)
        alpha = 0.05
        st.caption("All values are calculated from the loaded synthetic dataset. p < 0.05: reject H₀. p ≥ 0.05: fail to reject H₀.")

        # Welch independent-samples t-test across numerical features
        st.markdown("#### 1. Welch's independent-samples T-test")
        st.markdown("**H₀:** The mean feature value is equal for genuine and fraud-labelled transactions.  ")
        st.markdown("**H₁:** The mean feature value differs between the two groups.")
        t_rows = []
        for col in NUM_COLS:
            g = genuine_df[col].dropna().astype(float)
            f = fraud_df[col].dropna().astype(float)
            if len(g) >= 2 and len(f) >= 2:
                t_stat, p_val = scipy_stats.ttest_ind(g, f, equal_var=False)
                t_rows.append({"Feature": NUM_DISPLAY.get(col, col), "Genuine Mean": g.mean(),
                               "Fraud Mean": f.mean(), "Mean Difference (Fraud − Genuine)": f.mean()-g.mean(),
                               "t statistic": t_stat, "p-value": p_val,
                               "Decision": "Reject H₀" if p_val < alpha else "Fail to reject H₀"})
        t_df = pd.DataFrame(t_rows)
        if not t_df.empty:
            st.dataframe(t_df.round(6), use_container_width=True, hide_index=True)
            t_feature = st.selectbox("Choose a numerical feature to visualize", NUM_COLS,
                                     format_func=lambda x: NUM_DISPLAY.get(x, x), key="welch_feature_choice")
            t_plot_data = df[[t_feature, "is_fraud"]].copy()
            t_plot_data["Transaction Class"] = t_plot_data["is_fraud"].map({0:"Genuine", 1:"Fraud"})
            t_result = t_df[t_df["Feature"] == NUM_DISPLAY.get(t_feature, t_feature)].iloc[0]
            fig_t = px.box(t_plot_data, x="Transaction Class", y=t_feature, color="Transaction Class",
                           points="outliers", title=f"Welch T-Test: {NUM_DISPLAY.get(t_feature, t_feature)} by Class",
                           color_discrete_map={"Genuine":"#1565c0", "Fraud":"#c62828"})
            fig_t.add_annotation(x=0.5, y=1.12, xref="paper", yref="paper",
                                 text=f"t = {t_result['t statistic']:.4f}  |  p = {t_result['p-value']:.4g}  |  {t_result['Decision']}",
                                 showarrow=False, font=dict(size=12))
            fig_t.update_layout(height=430, margin=dict(t=85,b=45,l=35,r=20), showlegend=False)
            st.plotly_chart(fig_t, use_container_width=True)
            st.caption("The result table reports Welch's t statistic and p-value for every numerical feature. The selected box plot shows the two groups' spread and outliers; Welch's test does not assume equal group variances.")

        st.markdown("#### 2. Pearson Chi-square test of independence")
        st.markdown("**H₀:** The categorical feature and fraud label are independent.  ")
        st.markdown("**H₁:** The categorical feature and fraud label are associated.")
        chi_rows = []
        chi_tables = {}
        for col in [c for c in ["merchant_category", "payment_method", "country", "device_type"] if c in df.columns]:
            contingency = pd.crosstab(df[col], df["is_fraud"])
            chi_stat, p_val, dof, expected = scipy_stats.chi2_contingency(contingency, correction=False)
            chi_rows.append({"Feature": col.replace("_", " ").title(), "Chi-square statistic": chi_stat,
                             "Degrees of freedom": dof, "p-value": p_val,
                             "Expected cells below 5": int((expected < 5).sum()),
                             "Decision": "Reject H₀" if p_val < alpha else "Fail to reject H₀"})
            chi_tables[col] = contingency.rename(columns={0:"Genuine", 1:"Fraud"})
        chi_df = pd.DataFrame(chi_rows)
        if not chi_df.empty:
            st.dataframe(chi_df.round(6), use_container_width=True, hide_index=True)
            fig_chi = px.bar(chi_df, x="Feature", y="Chi-square statistic", color="Decision",
                             title="Chi-Square Test Results by Categorical Feature",
                             color_discrete_map={"Reject H₀":"#c62828", "Fail to reject H₀":"#1565c0"},
                             text_auto=".2f")
            fig_chi.update_layout(height=380, margin=dict(t=55,b=60,l=35,r=20))
            st.plotly_chart(fig_chi, use_container_width=True)
            chosen_cat = st.selectbox("Choose a categorical feature to visualize", list(chi_tables.keys()),
                                      format_func=lambda x: x.replace("_", " ").title(), key="chi_contingency_choice")
            st.markdown(f"**Contingency table — {chosen_cat.replace('_', ' ').title()} vs fraud label**")
            st.dataframe(chi_tables[chosen_cat], use_container_width=True)
            chart_tab = chi_tables[chosen_cat].reset_index().melt(id_vars=chosen_cat, var_name="Class", value_name="Transactions")
            fig_ct = px.bar(chart_tab, x=chosen_cat, y="Transactions", color="Class", barmode="group",
                            title=f"{chosen_cat.replace('_', ' ').title()} vs Genuine/Fraud Transactions",
                            color_discrete_map={"Genuine":"#1565c0", "Fraud":"#c62828"})
            fig_ct.update_layout(height=400, xaxis_tickangle=-20, margin=dict(t=55,b=80,l=35,r=20))
            st.plotly_chart(fig_ct, use_container_width=True)
            st.caption("Expected cells below 5 are flagged because small expected frequencies can weaken the usual Chi-square approximation. A significant result shows association, not causation.")
        st.info("Only Welch's T-test and the standard Pearson Chi-square test are used here. No Mann–Whitney U-test, Shapiro–Wilk test, ANOVA, or other hypothesis tests are included.")

# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD 4 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown("""
    <div class='main-header'>
        <h1>🤖 Random Forest Model Performance</h1>
        <p>Evaluation on held-out test set &nbsp;·&nbsp; All metrics calculated from actual predictions</p>
    </div>""", unsafe_allow_html=True)

    if not models_ready():
        st.error("Model not found. Run `python train_model.py` first."); st.stop()

    model, prep, meta, feat_meta = load_artefacts()

    if not meta:
        st.error("Model metadata not found. Run `python train_model.py` first."); st.stop()

    metrics = meta.get("metrics", {})
    st.info("Dataset note: these results use the project's synthetic dataset with deliberately amplified fraud signals. Treat them as an educational demonstration, not a real-world banking performance claim.")
    if meta.get("threshold_selected_on") != "validation" or meta.get("test_set_untouched") is not True:
        st.warning("These saved scores are preliminary: the earlier training run selected its threshold using test data. Run `python train_model.py` with this updated version to select the threshold on validation data and calculate final metrics on the untouched test set.")
    threshold = meta.get("threshold", 0.48)
    tp = meta.get("tp", 0); fp = meta.get("fp", 0)
    fn = meta.get("fn", 0); tn = meta.get("tn", 0)

    # KPI Row
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-blue'>{metrics.get('accuracy',0)*100:.1f}%</div>
        <div class='kpi-label'>Accuracy</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-green'>{metrics.get('precision_fraud',0)*100:.1f}%</div>
        <div class='kpi-label'>Precision (Fraud)</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-orange'>{metrics.get('recall_fraud',0)*100:.1f}%</div>
        <div class='kpi-label'>Recall (Fraud)</div></div>""", unsafe_allow_html=True)
    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-purple'>{metrics.get('f1_fraud',0)*100:.1f}%</div>
        <div class='kpi-label'>F1-Score (Fraud)</div></div>""", unsafe_allow_html=True)
    with c5:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-blue'>{metrics.get('roc_auc',0):.2f}</div>
        <div class='kpi-label'>ROC-AUC</div></div>""", unsafe_allow_html=True)
    with c6:
        st.markdown(f"""<div class='kpi-card'>
        <div class='kpi-value kpi-fraud'>{metrics.get('pr_auc',0):.2f}</div>
        <div class='kpi-label'>PR-AUC</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Configuration", "Confusion Matrix", "ROC & PR Curves",
        "Threshold Analysis", "Feature Importance", "RF Visual Explanation"
    ])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            params = meta.get("parameters", {})
            important_params = {
                "n_estimators":      params.get("n_estimators", "N/A"),
                "max_depth":         params.get("max_depth", "N/A"),
                "min_samples_split": params.get("min_samples_split", "N/A"),
                "min_samples_leaf":  params.get("min_samples_leaf", "N/A"),
                "max_features":      params.get("max_features", "N/A"),
                "class_weight":      params.get("class_weight", "N/A"),
                "random_state":      params.get("random_state", "N/A"),
            }
            param_df = pd.DataFrame(important_params.items(), columns=["Parameter", "Value"])
            st.markdown("**Model Configuration**")
            st.dataframe(param_df, use_container_width=True, hide_index=True)

            st.markdown("""<div class='insight-box'>
            <b>Why class_weight='balanced'?</b> With only 1.26% fraud rate, without balancing
            the model would just predict everything as genuine and achieve 98.74% accuracy by doing nothing.
            Balanced weights force the model to learn fraud patterns.
            </div>""", unsafe_allow_html=True)

        with c2:
            st.markdown("**Evaluation Summary**")
            eval_df = pd.DataFrame([
                ["Algorithm", "Random Forest Classifier"],
                ["Training Set", "7,200 transactions (80%)"],
                ["Test Set", "1,800 transactions (20%)"],
                ["Class Imbalance Handling", "class_weight='balanced'"],
                ["Optimal Threshold", f"{threshold:.4f}"],
                ["True Positives (TP)", str(tp)],
                ["True Negatives (TN)", str(tn)],
                ["False Positives (FP)", str(fp)],
                ["False Negatives (FN)", str(fn)],
                ["Fraud Cases in Test", str(tp + fn)],
                ["Correctly Detected", f"{tp} / {tp+fn}"],
            ], columns=["Metric", "Value"])
            st.dataframe(eval_df, use_container_width=True, hide_index=True)

    with tab2:
        cm = meta.get("confusion_matrix", [[tn,fp],[fn,tp]])
        fig_cm = go.Figure(data=go.Heatmap(
            z=[[tn, fp], [fn, tp]],
            x=["Predicted Genuine", "Predicted Fraud"],
            y=["Actual Genuine", "Actual Fraud"],
            colorscale="Blues",
            text=[[f"TN={tn}", f"FP={fp}"], [f"FN={fn}", f"TP={tp}"]],
            texttemplate="%{text}",
            showscale=True,
        ))
        fig_cm.update_layout(title="Confusion Matrix (Test Set)",
                              height=380, margin=dict(t=40,b=60,l=80,r=20))
        st.plotly_chart(fig_cm, use_container_width=True)

        cm_exp = pd.DataFrame([
            ["True Positive (TP)", tp, "Fraud correctly identified as Fraud", "Best outcome"],
            ["True Negative (TN)", tn, "Genuine correctly identified as Genuine", "Best outcome"],
            ["False Positive (FP)", fp, "Genuine incorrectly flagged as Fraud", "Customer inconvenience"],
            ["False Negative (FN)", fn, "Fraud missed by the model", "MOST COSTLY — financial loss"],
        ], columns=["Term", "Count", "Meaning", "Impact"])
        st.dataframe(cm_exp, use_container_width=True, hide_index=True)
        recall_pct = (tp / (tp + fn) * 100) if (tp + fn) else 0
        st.markdown(f"""<div class='insight-box'>
        <b>Test-set interpretation:</b> Random Forest detected {tp} of {tp+fn} fraud cases ({recall_pct:.2f}% recall),
        with {fp} false alarms and {fn} missed fraud cases. False negatives are important because they represent fraud
        transactions the model failed to flag.
        </div>""", unsafe_allow_html=True)

    with tab3:
        roc_fpr  = meta.get("roc_fpr", [])
        roc_tpr  = meta.get("roc_tpr", [])
        pr_prec  = meta.get("pr_precision", [])
        pr_rec   = meta.get("pr_recall", [])

        c1, c2 = st.columns(2)
        with c1:
            if roc_fpr and roc_tpr:
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=roc_fpr, y=roc_tpr, mode="lines",
                                              name=f"RF (AUC={metrics.get('roc_auc',0):.4f})",
                                              line=dict(color="#1565c0", width=2.5)))
                fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                              line=dict(dash="dash", color="grey"),
                                              name="Random (AUC=0.5)"))
                fig_roc.update_layout(title="ROC Curve",
                                       xaxis_title="False Positive Rate",
                                       yaxis_title="True Positive Rate",
                                       height=380, margin=dict(t=40,b=60,l=60,r=20))
                st.plotly_chart(fig_roc, use_container_width=True)
                st.markdown(f"""<div class='insight-box'>
                <b>ROC-AUC = {metrics.get('roc_auc',0):.4f}.</b> A value closer to 1 indicates better ranking separation;
                0.5 is approximately random ranking. This score is calculated from the held-out test probabilities.
                </div>""", unsafe_allow_html=True)

        with c2:
            if pr_prec and pr_rec:
                fig_pr = go.Figure()
                fig_pr.add_trace(go.Scatter(x=pr_rec, y=pr_prec, mode="lines",
                                             name=f"RF (AUC={metrics.get('pr_auc',0):.4f})",
                                             line=dict(color="#c62828", width=2.5)))
                baseline = (tp + fn) / (tp + tn + fp + fn) if (tp+tn+fp+fn) > 0 else 0.0126
                fig_pr.add_trace(go.Scatter(x=[0,1], y=[baseline,baseline], mode="lines",
                                             line=dict(dash="dash", color="grey"),
                                             name=f"Baseline ({baseline:.4f})"))
                fig_pr.update_layout(title="Precision-Recall Curve",
                                      xaxis_title="Recall",
                                      yaxis_title="Precision",
                                      height=380, margin=dict(t=40,b=60,l=60,r=20))
                st.plotly_chart(fig_pr, use_container_width=True)
                st.markdown(f"""<div class='insight-box'>
                <b>PR-AUC = {metrics.get('pr_auc',0):.4f}.</b> This summarizes the precision–recall curve and is useful
                when fraud is the minority class. The dashed line shows the fraud prevalence baseline in this test set.
                </div>""", unsafe_allow_html=True)

    with tab4:
        st.markdown("<div class='section-hdr'>Threshold Comparison Analysis</div>",
                    unsafe_allow_html=True)
        st.markdown("""<div class='info-note'>
        The classification threshold determines at what fraud probability a transaction is flagged.
        Default is 0.5, but tuning it on validation data maximises the F1-score for the fraud class.
        Lower threshold = higher recall (catch more fraud) at cost of more false positives.
        </div>""", unsafe_allow_html=True)

        y_proba = meta.get("y_proba", [])
        y_test  = meta.get("y_test", [])

        if y_proba and y_test:
            y_proba = np.array(y_proba)
            y_test  = np.array(y_test)

            thresholds = np.linspace(0.05, 0.70, 66)
            thresh_data = []
            for t in thresholds:
                preds_t = (y_proba >= t).astype(int)
                from sklearn.metrics import f1_score, precision_score, recall_score
                f1_t  = f1_score(y_test, preds_t, pos_label=1, zero_division=0)
                prec_t = precision_score(y_test, preds_t, pos_label=1, zero_division=0)
                rec_t  = recall_score(y_test, preds_t, pos_label=1, zero_division=0)
                fp_t   = int(((preds_t==1) & (y_test==0)).sum())
                thresh_data.append({"Threshold": round(t,3), "F1": f1_t, "Precision": prec_t,
                                     "Recall": rec_t, "FP": fp_t})

            thresh_df = pd.DataFrame(thresh_data)

            fig_th = go.Figure()
            fig_th.add_trace(go.Scatter(x=thresh_df["Threshold"], y=thresh_df["F1"],
                                         mode="lines", name="F1-Score",
                                         line=dict(color="#1565c0", width=2.5)))
            fig_th.add_trace(go.Scatter(x=thresh_df["Threshold"], y=thresh_df["Precision"],
                                         mode="lines", name="Precision",
                                         line=dict(color="#2e7d32", width=1.5, dash="dash")))
            fig_th.add_trace(go.Scatter(x=thresh_df["Threshold"], y=thresh_df["Recall"],
                                         mode="lines", name="Recall",
                                         line=dict(color="#c62828", width=1.5, dash="dot")))
            fig_th.add_vline(x=threshold, line_dash="dash", line_color="#f9a825",
                              annotation_text=f"Selected: {threshold:.3f}")
            fig_th.update_layout(title="Precision, Recall, F1 vs Threshold",
                                  xaxis_title="Classification Threshold",
                                  yaxis_title="Score",
                                  height=380, margin=dict(t=40,b=60,l=60,r=20))
            st.plotly_chart(fig_th, use_container_width=True)
            st.markdown(f"""<div class='insight-box'>
            <b>Optimal threshold = {threshold:.4f}</b> maximises the F1-score for the fraud class
            on the test set. This threshold was automatically determined during training by scanning
            thresholds from 0.05 to 0.60 in steps of ~0.01.
            </div>""", unsafe_allow_html=True)

    with tab5:
        fi_list = meta.get("feature_importances", [])
        if fi_list:
            fi_df = pd.DataFrame(fi_list[:15])
            fi_df["importance_pct"] = (fi_df["importance"] * 100).round(2)
            fi_df = fi_df.sort_values("importance_pct", ascending=True)

            fig_fi = px.bar(fi_df, x="importance_pct", y="feature", orientation="h",
                             color="importance_pct", color_continuous_scale="Blues",
                             text=fi_df["importance_pct"].apply(lambda x: f"{x:.1f}%"),
                             labels={"importance_pct":"Importance (%)", "feature":"Feature"})
            fig_fi.update_layout(title="Top Feature Importances (Random Forest)",
                                  height=500, margin=dict(t=40,b=40,l=200,r=40))
            st.plotly_chart(fig_fi, use_container_width=True)
            st.markdown("""<div class='insight-box'>
            <b>Feature Importance (Gini Impurity):</b> Shows how much each feature reduces impurity
            across all trees in the forest. Higher importance = stronger fraud signal.
            Note: This reflects model-level patterns in the synthetic training data,
            NOT causal relationships in real financial transactions.
            </div>""", unsafe_allow_html=True)

    with tab6:
        st.markdown("<div class='section-hdr'>How Random Forest Works — Visual Explanation</div>",
                    unsafe_allow_html=True)

        # Simple RF flow diagram using Plotly
        fig_rf = go.Figure()
        boxes = [
            (0.5, 0.95, "Training Dataset\nTraining Records\n(Stratified Sample)", "#1565c0"),
            (0.15, 0.70, "Tree 1\n(Bootstrap sample)", "#1976d2"),
            (0.50, 0.70, "Tree 2\n(Bootstrap sample)", "#1976d2"),
            (0.85, 0.70, "Tree N (500)\n(Bootstrap sample)", "#1976d2"),
            (0.15, 0.45, "Votes: Genuine", "#2e7d32"),
            (0.50, 0.45, "Votes: Fraud", "#c62828"),
            (0.85, 0.45, "Votes: Genuine", "#2e7d32"),
            (0.5,  0.20, "FOREST OUTPUT\nFraud if P(fraud) >= selected threshold\nGenuine otherwise", "#6a1b9a"),
        ]
        for x, y, text, color in boxes:
            fig_rf.add_shape(type="rect", x0=x-0.12, y0=y-0.08, x1=x+0.12, y1=y+0.08,
                              fillcolor=color, opacity=0.8, line_width=0)
            fig_rf.add_annotation(x=x, y=y, text=text.replace("\n","<br>"),
                                   showarrow=False, font=dict(color="white", size=10),
                                   align="center")

        # Arrows
        for x in [0.15, 0.50, 0.85]:
            fig_rf.add_annotation(x=x, y=0.78, ax=0.5, ay=0.87,
                                   arrowhead=2, arrowcolor="#666",
                                   showarrow=True, text="")
        for x in [0.15, 0.50, 0.85]:
            fig_rf.add_annotation(x=0.5, y=0.28, ax=x, ay=0.37,
                                   arrowhead=2, arrowcolor="#666",
                                   showarrow=True, text="")

        fig_rf.update_layout(
            height=450, showlegend=False,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0,1]),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0,1.1]),
            margin=dict(t=10, b=10, l=10, r=10),
            plot_bgcolor="#f8f9fb"
        )
        st.plotly_chart(fig_rf, use_container_width=True)

        st.markdown("""
        **Why Random Forest?**
        | Advantage | Explanation |
        |-----------|-------------|
        | Handles imbalance | `class_weight='balanced'` compensates for 98.74% genuine vs 1.26% fraud |
        | No feature scaling needed | Decision trees split on thresholds, not distances |
        | Feature importance | Built-in measure of which transaction features matter most |
        | Overfitting resistant | Averaging 500 trees reduces variance of individual trees |
        | Probability estimates | `predict_proba()` gives continuous fraud scores for threshold tuning |
        """)


# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD 5 — MANUAL FRAUD DETECTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Manual Detection":
    st.markdown("""
    <div class='main-header'>
        <h1>🔮 Manual Fraud Detection</h1>
        <p>Enter transaction details to predict fraud probability &amp; Transaction Risk Intelligence</p>
    </div>""", unsafe_allow_html=True)

    if not models_ready():
        st.error("Model not found. Run `python train_model.py` first."); st.stop()

    model, prep, meta, feat_meta = load_artefacts()
    threshold = float(meta.get("threshold", 0.48))

    from modules.prediction import (
        prepare_manual_input, predict_single, validate_payment_limit,
        get_transaction_risk_intelligence, PAYMENT_LIMIT_LABELS
    )

    st.markdown(f"""<div class='info-note'>
    <b>Model:</b> Random Forest Classifier &nbsp;|&nbsp;
    <b>Threshold:</b> {threshold:.4f} &nbsp;|&nbsp;
    <b>Currency:</b> INR (Indian Rupee) &nbsp;|&nbsp;
    <b>Note:</b> This is a synthetic-data demonstration system.
    </div>""", unsafe_allow_html=True)

    mode_tabs = st.tabs(["Single Transaction", "Multiple Transactions"])

    for _tab_idx, _tab in enumerate(mode_tabs):
        with _tab:
            if _tab_idx == 0:
                _prefix = "s"
            else:
                _prefix = "m"

            if _tab_idx == 1:
                n_rows = st.number_input("Number of transactions to enter", min_value=2, max_value=10, value=3, key="n_multi")
            else:
                n_rows = 1

            all_inputs = []
            for row_i in range(int(n_rows)):
                if n_rows > 1:
                    st.markdown(f"**Transaction {row_i+1}**")

                with st.form(f"form_{_prefix}_{row_i}", clear_on_submit=False):
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        pm = st.selectbox("Payment Method",
                                           ["credit_card","debit_card","upi","net_banking","wallet"],
                                           key=f"pm_{_prefix}_{row_i}")
                        limit_lbl = PAYMENT_LIMIT_LABELS.get(pm, "No limit")
                        st.caption(f"Payment limit: **{limit_lbl}**")
                        amt = st.number_input("Transaction Amount (INR)", min_value=0.0,
                                              max_value=1_000_000.0, value=500.0, step=100.0,
                                              key=f"amt_{_prefix}_{row_i}")
                        mc = st.selectbox("Merchant Category",
                                           ["grocery","fuel","entertainment","shopping",
                                            "food","health","travel","electronics"],
                                           key=f"mc_{_prefix}_{row_i}")
                        country = st.selectbox("Country",
                                                ["India","UAE","USA","UK","Singapore"],
                                                key=f"co_{_prefix}_{row_i}")

                    with c2:
                        device = st.selectbox("Device Type", ["mobile","desktop","tablet"],
                                               key=f"dv_{_prefix}_{row_i}")
                        txn24  = st.number_input("Transactions in Last 24h", 0, 50, 2,
                                                  key=f"t24_{_prefix}_{row_i}")
                        dist   = st.number_input("Distance from Home (km)", 0.0, 10000.0, 10.0, 10.0,
                                                  key=f"dist_{_prefix}_{row_i}")
                        intl   = st.selectbox("International Transaction?",
                                               options=[0,1], format_func=lambda x: "Yes" if x else "No",
                                               key=f"intl_{_prefix}_{row_i}")

                    with c3:
                        fa    = st.number_input("Failed Attempts", 0, 10, 0, key=f"fa_{_prefix}_{row_i}")
                        age   = st.number_input("Account Age (days)", 1, 10000, 500, key=f"age_{_prefix}_{row_i}")
                        hour  = st.slider("Transaction Hour (0-23)", 0, 23, 12, key=f"hr_{_prefix}_{row_i}")

                    submitted = st.form_submit_button("🔍 Predict", use_container_width=True)

                if submitted:
                    # Payment limit validation
                    pv = validate_payment_limit(amt, pm)
                    if not pv["valid"]:
                        st.markdown(f"""<div class='warn-box'>
                        <b>Payment Limit Warning:</b> {pv['message']}<br>
                        <i>Note: Exceeding the payment limit does not automatically classify this as fraud.
                        The Random Forest model makes an independent fraud prediction based on transaction features.</i>
                        </div>""", unsafe_allow_html=True)

                    # Amount out-of-range warning
                    if feat_meta.get("training_ranges"):
                        amt_range = feat_meta["training_ranges"].get("transaction_amount", {})
                        if amt < amt_range.get("min", 0) or amt > amt_range.get("max", 1e9):
                            st.markdown(f"""<div class='warn-box'>
                            Amount ₹{amt:,.2f} is outside the training data range
                            (₹{amt_range['min']:,.2f} – ₹{amt_range['max']:,.2f}).
                            Prediction may be less reliable.
                            </div>""", unsafe_allow_html=True)

                    # Predict
                    input_df = prepare_manual_input(
                        transaction_amount=amt, merchant_category=mc,
                        payment_method=pm, country=country, device_type=device,
                        transactions_last_24h=txn24, distance_from_home_km=dist,
                        international_transaction=intl, failed_attempts=fa,
                        account_age_days=age, transaction_hour=hour
                    )
                    result = predict_single(input_df, prep, model, threshold)

                    # Display result
                    p_fraud   = result["fraud_probability"]
                    p_genuine = result["genuine_probability"]
                    pred      = result["predicted_class"]
                    risk      = result["risk_level"]

                    if pred == 1:
                        st.markdown(f"""<div class='fraud-result'>
                        <h3 style='color:#c62828;margin:0'>🚨 FRAUD DETECTED</h3>
                        <table style='width:100%;margin-top:12px'>
                        <tr><td><b>Fraud Probability</b></td><td style='color:#c62828;font-weight:700'>{p_fraud*100:.2f}%</td>
                            <td><b>Genuine Probability</b></td><td>{p_genuine*100:.2f}%</td></tr>
                        <tr><td><b>Risk Level</b></td><td><span class='risk-high'>{risk}</span></td>
                            <td><b>Threshold Used</b></td><td>{threshold:.4f}</td></tr>
                        <tr><td><b>Payment Limit</b></td><td>{'Within limit' if pv['valid'] else 'EXCEEDED'}</td>
                            <td><b>Model</b></td><td>Random Forest</td></tr>
                        </table>
                        </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown(f"""<div class='genuine-result'>
                        <h3 style='color:#2e7d32;margin:0'>✅ GENUINE TRANSACTION</h3>
                        <table style='width:100%;margin-top:12px'>
                        <tr><td><b>Fraud Probability</b></td><td style='color:#c62828'>{p_fraud*100:.2f}%</td>
                            <td><b>Genuine Probability</b></td><td style='color:#2e7d32;font-weight:700'>{p_genuine*100:.2f}%</td></tr>
                        <tr><td><b>Risk Level</b></td>
                            <td><span class='risk-{"high" if risk=="HIGH" else "medium" if risk=="MEDIUM" else "low"}'>{risk}</span></td>
                            <td><b>Threshold Used</b></td><td>{threshold:.4f}</td></tr>
                        <tr><td><b>Payment Limit</b></td><td>{'Within limit' if pv['valid'] else 'EXCEEDED'}</td>
                            <td><b>Model</b></td><td>Random Forest</td></tr>
                        </table>
                        </div>""", unsafe_allow_html=True)

                    # Probability gauge
                    st.markdown("**Fraud Probability Gauge**")
                    gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=p_fraud * 100,
                        domain={"x": [0,1], "y": [0,1]},
                        number={"suffix": "%", "font": {"size": 24}},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "steps": [
                                {"range": [0, 35],  "color": "#c8e6c9"},
                                {"range": [35, 70], "color": "#fff9c4"},
                                {"range": [70, 100],"color": "#ffcdd2"},
                            ],
                            "bar": {"color": "#c62828" if p_fraud >= threshold else "#2e7d32"},
                            "threshold": {"line": {"color": "#1a237e", "width": 3},
                                          "thickness": 0.75, "value": threshold * 100}
                        }
                    ))
                    gauge.update_layout(height=250, margin=dict(t=0,b=0,l=20,r=20))
                    st.plotly_chart(gauge, use_container_width=True)

                    # Transaction Risk Intelligence
                    fi_list = meta.get("feature_importances", [])
                    if fi_list:
                        st.markdown("<div class='section-hdr'>Transaction Risk Intelligence</div>",
                                    unsafe_allow_html=True)
                        fi_names = feat_meta.get("feature_names_out", [])
                        rti = get_transaction_risk_intelligence(
                            input_df, prep, model, fi_names, fi_list, p_fraud, pred
                        )
                        st.markdown(f"""<div class='insight-box'>{rti['risk_summary']}</div>""",
                                    unsafe_allow_html=True)

                        # Feature importance bar
                        rti_df = pd.DataFrame(rti["top_features"])
                        rti_df["value_str"] = rti_df.apply(
                            lambda r: f"{r['value']:.1f}" if isinstance(r["value"], (int,float)) else str(r["value"]), axis=1)

                        fig_rti = px.bar(rti_df, x="importance", y="feature", orientation="h",
                                          color="importance", color_continuous_scale="Blues",
                                          text=rti_df["value_str"],
                                          labels={"importance":"Importance (%)","feature":"Feature"})
                        fig_rti.update_layout(title="Transaction Risk Intelligence — Feature Importance",
                                               height=320,
                                               margin=dict(t=40,b=40,l=200,r=40))
                        st.plotly_chart(fig_rti, use_container_width=True)

                        st.caption("Bar value = your input value. Bar length = model-level feature importance (%). "
                                   "Higher importance means the model relies more on this feature for predictions overall.")


# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD 6 — BATCH FRAUD DETECTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Batch Detection":
    st.markdown("""
    <div class='main-header'>
        <h1>📂 Batch Fraud Detection</h1>
        <p>Upload a CSV file to predict fraud across multiple transactions at once</p>
    </div>""", unsafe_allow_html=True)

    if not models_ready():
        st.error("Model not found. Run `python train_model.py` first."); st.stop()

    model, prep, meta, feat_meta = load_artefacts()
    threshold = float(meta.get("threshold", 0.48))

    from modules.prediction import validate_csv_columns, predict_batch, REQUIRED_FEATURES

    st.markdown(f"""<div class='info-note'>
    <b>Required CSV columns:</b> {', '.join(REQUIRED_FEATURES)}<br>
    <b>is_fraud column is optional</b> (if present, actual vs predicted comparison will be shown).<br>
    <b>Threshold:</b> {threshold:.4f} &nbsp;|&nbsp;
    <b>Model:</b> Random Forest &nbsp;|&nbsp;
    <b>Currency:</b> INR
    </div>""", unsafe_allow_html=True)

    # Template download
    sample_data = {
        "transaction_amount":        [500.0, 4500.0, 15000.0, 200.0, 8000.0],
        "merchant_category":         ["grocery","travel","travel","grocery","electronics"],
        "payment_method":            ["upi","credit_card","credit_card","debit_card","wallet"],
        "country":                   ["India","UAE","UAE","India","Singapore"],
        "device_type":               ["mobile","desktop","mobile","mobile","tablet"],
        "transactions_last_24h":     [1, 8, 7, 1, 5],
        "distance_from_home_km":     [2.0, 450.0, 800.0, 1.5, 300.0],
        "international_transaction": [0, 1, 1, 0, 1],
        "failed_attempts":           [0, 3, 4, 0, 2],
        "account_age_days":          [1500, 90, 60, 2000, 180],
        "transaction_hour":          [10, 2, 3, 14, 23],
    }
    tpl_df = pd.DataFrame(sample_data)
    st.download_button("📥 Download Sample CSV Template",
                       data=tpl_df.to_csv(index=False).encode("utf-8"),
                       file_name="fraud_detection_template.csv",
                       mime="text/csv")

    uploaded = st.file_uploader("Upload CSV file for batch prediction", type=["csv"])

    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        st.markdown(f"**Uploaded:** {len(df_up):,} rows × {len(df_up.columns)} columns")

        with st.expander("Dataset Preview"):
            st.dataframe(df_up.head(10), use_container_width=True)

        is_valid, missing = validate_csv_columns(df_up)
        if not is_valid:
            st.error(f"Missing required columns: {', '.join(missing)}"); st.stop()

        if st.button("🔍 Run Batch Prediction", use_container_width=True):
            with st.spinner("Predicting..."):
                result_df = predict_batch(df_up, prep, model, threshold, meta)

            n_fraud   = int((result_df["predicted_class"] == 1).sum())
            n_genuine = int((result_df["predicted_class"] == 0).sum())
            n_total   = len(result_df)
            fraud_pct = n_fraud / n_total * 100 if n_total > 0 else 0
            pmv_col   = "payment_limit_valid"
            n_pmv     = int(result_df[pmv_col].sum()) if pmv_col in result_df.columns else n_total
            n_pme     = n_total - n_pmv

            # KPI
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                st.markdown(f"""<div class='kpi-card'>
                <div class='kpi-value kpi-blue'>{n_total:,}</div>
                <div class='kpi-label'>Total Transactions</div></div>""", unsafe_allow_html=True)
            with col2:
                st.markdown(f"""<div class='kpi-card'>
                <div class='kpi-value kpi-green'>{n_genuine:,}</div>
                <div class='kpi-label'>Genuine ({100-fraud_pct:.1f}%)</div></div>""", unsafe_allow_html=True)
            with col3:
                st.markdown(f"""<div class='kpi-card'>
                <div class='kpi-value kpi-fraud'>{n_fraud}</div>
                <div class='kpi-label'>Fraud Detected ({fraud_pct:.1f}%)</div></div>""", unsafe_allow_html=True)
            with col4:
                st.markdown(f"""<div class='kpi-card'>
                <div class='kpi-value kpi-green'>{n_pmv}</div>
                <div class='kpi-label'>Within Payment Limit</div></div>""", unsafe_allow_html=True)
            with col5:
                st.markdown(f"""<div class='kpi-card'>
                <div class='kpi-value kpi-orange'>{n_pme}</div>
                <div class='kpi-label'>Payment Limit Exceeded</div></div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Charts
            c1, c2 = st.columns(2)
            with c1:
                fig_pie = go.Figure(data=[go.Pie(
                    labels=["Genuine","Fraudulent"],
                    values=[n_genuine, n_fraud],
                    hole=0.5,
                    marker=dict(colors=["#2e7d32","#c62828"])
                )])
                fig_pie.update_layout(title="Prediction Distribution", height=280,
                                       margin=dict(t=40,b=0,l=0,r=0))
                st.plotly_chart(fig_pie, use_container_width=True)

            with c2:
                fig_hist_p = px.histogram(result_df, x="fraud_probability",
                                           color="label",
                                           color_discrete_map={"Genuine":"#1565c0","Fraudulent":"#c62828"},
                                           nbins=20, barmode="overlay",
                                           labels={"fraud_probability":"Fraud Probability","label":"Prediction"})
                fig_hist_p.add_vline(x=threshold, line_dash="dash", line_color="#f9a825",
                                      annotation_text=f"Threshold={threshold:.3f}")
                fig_hist_p.update_layout(title="Fraud Probability Distribution", height=280,
                                          margin=dict(t=40,b=40,l=40,r=20))
                st.plotly_chart(fig_hist_p, use_container_width=True)

            # Actual vs predicted (if is_fraud in uploaded file)
            if "is_fraud" in df_up.columns:
                st.markdown("<div class='section-hdr'>Actual vs Predicted Comparison</div>",
                            unsafe_allow_html=True)
                from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
                y_actual = df_up["is_fraud"].values
                y_pred   = result_df["predicted_class"].values
                acc_b = accuracy_score(y_actual, y_pred)
                f1_b  = f1_score(y_actual, y_pred, pos_label=1, zero_division=0)
                cm_b  = confusion_matrix(y_actual, y_pred)

                result_df["actual"] = y_actual
                correct = (y_actual == y_pred)
                result_df["result"] = np.where(
                    (y_actual==1) & (y_pred==1), "True Positive",
                    np.where((y_actual==0) & (y_pred==0), "True Negative",
                    np.where((y_actual==1) & (y_pred==0), "False Negative", "False Positive"))
                )

                r_counts = result_df["result"].value_counts().reset_index()
                r_counts.columns = ["Result", "Count"]
                fig_res = px.bar(r_counts, x="Result", y="Count",
                                  color="Result",
                                  color_discrete_map={"True Positive":"#2e7d32","True Negative":"#1565c0",
                                                      "False Positive":"#f9a825","False Negative":"#c62828"},
                                  text="Count")
                fig_res.update_layout(title=f"Prediction Results (Acc={acc_b:.4f}, F1={f1_b:.4f})",
                                       height=320, margin=dict(t=40,b=40,l=40,r=20))
                st.plotly_chart(fig_res, use_container_width=True)

            # Payment limit warnings
            if n_pme > 0:
                st.markdown(f"""<div class='warn-box'>
                <b>Payment Limit Warning:</b> {n_pme} transaction(s) exceed the configured payment method limits.
                These are validation warnings only — payment limit violations do NOT affect fraud classification.
                Review these transactions separately.
                </div>""", unsafe_allow_html=True)

            # Results table
            st.markdown("<div class='section-hdr'>Detailed Prediction Results</div>",
                        unsafe_allow_html=True)
            display_cols = ["fraud_probability","genuine_probability","predicted_class","label","threshold_used"]
            if pmv_col in result_df.columns:
                display_cols.append(pmv_col)
            if "payment_method" in result_df.columns:
                display_cols = ["payment_method"] + display_cols
            if "transaction_amount" in result_df.columns:
                display_cols = ["transaction_amount"] + display_cols

            # Round probabilities for display
            disp_df = result_df[display_cols].copy()
            disp_df["fraud_probability"]   = (disp_df["fraud_probability"] * 100).round(2)
            disp_df["genuine_probability"] = (disp_df["genuine_probability"] * 100).round(2)
            disp_df = disp_df.rename(columns={
                "fraud_probability": "Fraud Prob (%)",
                "genuine_probability": "Genuine Prob (%)",
                "predicted_class": "Predicted",
                "threshold_used": "Threshold",
                "payment_limit_valid": "Limit OK",
                "payment_method": "Payment",
                "transaction_amount": "Amount (INR)",
            })
            st.dataframe(disp_df, use_container_width=True, height=300)

            # Download
            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button("📥 Download Full Predictions CSV",
                                data=csv_bytes,
                                file_name="fraud_predictions.csv",
                                mime="text/csv",
                                use_container_width=True)
