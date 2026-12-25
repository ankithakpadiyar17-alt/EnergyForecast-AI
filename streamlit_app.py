import os
import joblib
import pandas as pd
import streamlit as st
from src.anomaly import detect_anomalies

st.set_page_config(
    page_title="AI Energy Consumption Forecasting",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

:root {
    --bg-canvas: #0E1014;
    --bg-elevated: #151821;
    --bg-card: #1C202B;
    --border-hairline: #262B38;
    --text-primary: #F2F4F8;
    --text-muted: #98A1B3;
    --violet: #A78BFA;
    --violet-soft: #C4B5FD;
    --violet-tint: #232033;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

.stApp {
    background-color: var(--bg-canvas);
}

section[data-testid="stSidebar"] {
    background-color: var(--bg-elevated);
    border-right: 1px solid var(--border-hairline);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1320px;
}

h1, h2, h3 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}

.en-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 1.25rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid var(--border-hairline);
    gap: 1rem;
    flex-wrap: wrap;
}

.en-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--violet-soft);
    margin-bottom: 0.35rem;
}

.en-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.2;
    margin: 0;
}

.en-subtitle {
    font-size: 0.92rem;
    color: var(--text-muted);
    margin-top: 0.35rem;
}

.en-pill-group {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}

.en-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    padding: 0.35rem 0.7rem;
    border-radius: 6px;
    border: 1px solid var(--border-hairline);
    background-color: var(--bg-elevated);
    color: var(--text-muted);
}

.en-pill-active {
    border-color: rgba(167, 139, 250, 0.35);
    background-color: var(--violet-tint);
    color: var(--violet-soft);
}

.en-kpi-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    padding: 1.15rem 1.35rem;
}

.en-kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.4rem;
}

.en-kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.55rem;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
}

.en-pred-banner {
    background-color: var(--violet-tint);
    border: 1px solid rgba(167, 139, 250, 0.35);
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1.25rem;
}

.stButton > button {
    border-radius: 8px !important;
    background-color: var(--violet) !important;
    color: #0E1014 !important;
    border: 1px solid var(--violet) !important;
    font-weight: 600 !important;
}

.stButton > button:hover {
    background-color: var(--violet-soft) !important;
    border-color: var(--violet-soft) !important;
}
</style>
""", unsafe_allow_html=True)

# Load model
try:
    model = joblib.load("models/energy_model.pkl")
except Exception:
    st.error("Model not found at `models/energy_model.pkl`. Run `python main.py` first.")
    st.stop()


def process_uploaded_file(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()
    for col in df.columns:
        if "datetime" in col.lower():
            df[col] = pd.to_datetime(df[col])
            df.set_index(col, inplace=True)
            break
    df.rename(columns={df.columns[0]: "Energy"}, inplace=True)
    return df


@st.cache_data
def load_default_data():
    folder = "data" if os.path.isdir("data") and any(f.endswith(".csv") for f in os.listdir("data")) else "."
    all_data = []
    for file in os.listdir(folder):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(folder, file))
            df.columns = df.columns.str.strip()
            for col in df.columns:
                if "datetime" in col.lower():
                    df[col] = pd.to_datetime(df[col])
                    df.set_index(col, inplace=True)
                    break
            df.rename(columns={df.columns[0]: "Energy"}, inplace=True)
            df["region"] = file.replace(".csv", "")
            all_data.append(df)
    return pd.concat(all_data)


with st.sidebar:
    st.markdown("### Dataset & Inputs")
    uploaded_file = st.file_uploader("Upload Custom CSV", type=["csv"])

    st.markdown("---")
    st.markdown("### Load Forecast Inputs")
    hour = st.slider("Hour of Day", 0, 23, 12)
    day = st.slider("Day of Week (0 = Mon)", 0, 6, 3)
    month = st.slider("Month", 1, 12, 6)
    lag_1 = st.number_input("Previous Hour Energy (MW)", value=10000)
    lag_24 = st.number_input("Previous Day Same Hour (MW)", value=12000)
    rolling = st.number_input("24h Rolling Average (MW)", value=11000)
    predict_clicked = st.button("Run Load Forecast", use_container_width=True)

if uploaded_file is not None:
    data = process_uploaded_file(uploaded_file)
    source_label = "CUSTOM CSV"
else:
    data = load_default_data()
    source_label = "DEFAULT GRID DATA"

anomaly_data = detect_anomalies(data.copy())
anomalies = anomaly_data[anomaly_data["anomaly"] != 0]
peak_hour = int(data.groupby(data.index.hour)["Energy"].mean().idxmax())
avg_usage = float(data["Energy"].mean())
max_usage = float(data["Energy"].max())

st.markdown(f"""
<div class="en-header">
  <div>
    <div class="en-eyebrow">Grid Operations &amp; Time-Series Forecasting</div>
    <h1 class="en-title">Electricity Demand Forecasting</h1>
    <div class="en-subtitle">Hourly megawatt load prediction, anomaly spike detection, and regional consumption telemetry.</div>
  </div>
  <div class="en-pill-group">
    <span class="en-pill en-pill-active">● {source_label}</span>
    <span class="en-pill">{len(data):,} RECORDS</span>
  </div>
</div>
""", unsafe_allow_html=True)

if predict_clicked:
    features = [[hour, day, month, lag_1, lag_24, rolling]]
    pred = model.predict(features)
    st.markdown(f"""
    <div class="en-pred-banner">
      <div class="en-kpi-label" style="color: #C4B5FD;">Predicted Grid Load (Hour {hour:02d}:00 · Month {month})</div>
      <div class="en-kpi-value" style="font-size: 1.9rem;">{pred[0]:,.2f} MW</div>
    </div>
    """, unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f'<div class="en-kpi-card"><div class="en-kpi-label">Peak Usage Hour</div><div class="en-kpi-value">{peak_hour:02d}:00</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="en-kpi-card"><div class="en-kpi-label">Average Load</div><div class="en-kpi-value">{avg_usage:,.1f} MW</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="en-kpi-card"><div class="en-kpi-label">Peak Recorded Load</div><div class="en-kpi-value">{max_usage:,.1f} MW</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="en-kpi-card"><div class="en-kpi-label">Detected Anomalies</div><div class="en-kpi-value">{len(anomalies):,}</div></div>', unsafe_allow_html=True)

st.markdown("<div style='height: 1.25rem'></div>", unsafe_allow_html=True)

tab_trend, tab_anomaly, tab_region, tab_dist = st.tabs([
    "Energy Trend & Insights",
    "Anomaly Detection",
    "Region-Wise Analysis",
    "Load Distribution",
])

with tab_trend:
    st.markdown("#### Hourly Consumption Trend (First 1,000 Samples)")
    st.line_chart(data["Energy"].head(1000), color="#A78BFA")

    trend = data["Energy"].tail(50)
    direction = "increasing" if trend.iloc[-1] > trend.iloc[0] else "decreasing"
    st.info(f"Recent 50-hour load trajectory is **{direction}**. Peak demand averages at **{peak_hour:02d}:00**.")

with tab_anomaly:
    st.markdown("#### Energy Spike & Anomaly Detection")
    st.line_chart(anomaly_data["Energy"].head(500), color="#C4B5FD")
    if not anomalies.empty:
        st.warning(f"{len(anomalies):,} anomalous consumption intervals detected across the dataset.")
    else:
        st.success("Energy usage is stable with no anomalous spikes detected.")

with tab_region:
    if "region" in data.columns:
        regions = data["region"].unique()
        selected_region = st.selectbox("Select Grid Region", regions)
        filtered = data[data["region"] == selected_region]
        st.line_chart(filtered["Energy"].head(500), color="#A78BFA")
    else:
        st.info("Region column is not present in the uploaded CSV.")

with tab_dist:
    st.markdown("#### Load Distribution (First 100 Samples)")
    st.bar_chart(data["Energy"].head(100), color="#A78BFA")
