from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.intrusion_pipeline import (  # noqa: E402
    MODEL_DIR,
    PROCESSED_PATH,
    VISUAL_DIR,
    load_trained_model,
    predict_custom_traffic,
)


st.set_page_config(page_title="Smart Network Intrusion Detector", layout="wide")
st.title("Smart Network Intrusion Detector")

try:
    _, _, metadata = load_trained_model()
except FileNotFoundError:
    st.warning("Model artifacts were not found. Run `python train_model.py` first.")
    st.stop()

metrics_path = MODEL_DIR / "model_metrics.csv"
metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
data = pd.read_csv(PROCESSED_PATH) if PROCESSED_PATH.exists() else pd.DataFrame()

st.subheader("Detection Model Performance")
if not metrics.empty:
    st.dataframe(metrics, use_container_width=True)

col1, col2, col3 = st.columns(3)
if not data.empty:
    col1.metric("Connections analyzed", f"{len(data):,}")
    col2.metric("Intrusion share", f"{data['is_intrusion'].mean() * 100:.1f}%")
    col3.metric("Best model", metadata["best_model"])
else:
    col1.metric("Best model", metadata["best_model"])

st.subheader("Analyze a Network Connection")
with st.form("traffic_form"):
    left, middle, right = st.columns(3)
    duration = left.number_input("Connection duration", min_value=0, max_value=100000, value=0)
    protocol_type = left.selectbox("Protocol type", ["tcp", "udp", "icmp"])
    service = left.selectbox("Service", ["http", "private", "ftp_data", "smtp", "domain_u", "eco_i", "ftp", "telnet"])
    flag = left.selectbox("Connection flag", ["SF", "REJ", "S0", "RSTR", "RSTO"])

    src_bytes = middle.number_input("Source bytes", min_value=0, max_value=10000000, value=300)
    dst_bytes = middle.number_input("Destination bytes", min_value=0, max_value=10000000, value=900)
    failed_logins = middle.number_input("Failed login attempts", min_value=0, max_value=20, value=0)
    logged_in = middle.selectbox("Logged in", [1, 0], format_func=lambda value: "Yes" if value else "No")

    count = right.slider("Connections to same host", 1, 511, 12)
    srv_count = right.slider("Connections to same service", 1, 511, 10)
    same_srv_rate = right.slider("Same service rate", 0.0, 1.0, 1.0, 0.01)
    diff_srv_rate = right.slider("Different service rate", 0.0, 1.0, 0.0, 0.01)
    dst_host_srv_count = right.slider("Destination host service count", 1, 255, 120)

    submitted = st.form_submit_button("Analyze Traffic")

if submitted:
    result = predict_custom_traffic(
        duration=int(duration),
        protocol_type=protocol_type,
        service=service,
        flag=flag,
        src_bytes=int(src_bytes),
        dst_bytes=int(dst_bytes),
        num_failed_logins=int(failed_logins),
        logged_in=int(logged_in),
        count=int(count),
        srv_count=int(srv_count),
        same_srv_rate=float(same_srv_rate),
        diff_srv_rate=float(diff_srv_rate),
        dst_host_srv_count=int(dst_host_srv_count),
    )
    if result["prediction"] == 1:
        st.error(f"{result['label']} | confidence {result['confidence']:.2%}")
    else:
        st.success(f"{result['label']} | confidence {result['confidence']:.2%}")
    st.info(f"Anomaly detector: {result['anomaly_flag']} | score {result['anomaly_score']}")

st.subheader("Security Analytics")
figure_files = [
    "attack_distribution.png",
    "normal_vs_malicious.png",
    "feature_importance.png",
    "prediction_comparison.png",
    "confusion_matrix.png",
]
columns = st.columns(2)
for index, filename in enumerate(figure_files):
    path = VISUAL_DIR / filename
    if path.exists():
        columns[index % 2].image(str(path), use_container_width=True)

