from pathlib import Path
import json
import sys
import zipfile
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.data_utils import load_data, find_csv, numeric_columns, time_column, documented_events, data_summary
from src.model import fit_anomaly_model, feature_deviation
from src.decision import compare_detectors, build_inspection_schedule

st.set_page_config(page_title="MachineGuard | Predictive Maintenance", page_icon="⚙️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root{--navy:#0b1d35;--blue:#2878c8;--ink:#172b45;--muted:#64748b}
[data-testid="stAppViewContainer"]{background:#f3f7fc}
[data-testid="stHeader"]{background:rgba(243,247,252,.95)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b172b 0%,#102b4a 58%,#123b63 100%)}
[data-testid="stSidebar"] *{color:#eaf2ff}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:#a9bfd8}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#c5d5e8}
[data-testid="stSidebar"] div.stButton > button{
    width:100%; min-height:2.35rem; text-align:left; justify-content:flex-start;
    background:rgba(255,255,255,.055); color:#d8e5f5;
    border:1px solid rgba(190,213,240,.10); border-radius:9px;
    padding:.45rem .72rem; font-weight:500; transition:all .15s ease;
}
[data-testid="stSidebar"] div.stButton > button:hover{
    background:rgba(68,139,211,.22); border-color:rgba(130,184,238,.45); color:#fff;
}
[data-testid="stSidebar"] div.stButton > button[kind="primary"]{
    background:linear-gradient(90deg,#245b91,#2878c8); color:#fff;
    border:1px solid #5597d4; box-shadow:0 3px 10px rgba(0,0,0,.14); font-weight:700;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2{color:#fff;font-size:1.12rem}
[data-testid="stSidebar"] hr{border-color:rgba(210,228,248,.15)}
.block-container{padding-top:1.35rem;padding-bottom:2.4rem;max-width:1500px}
h1,h2,h3{color:#172b45;letter-spacing:-.025em}
[data-testid="stMetric"]{background:#fff;border:1px solid #e1eaf4;padding:13px 15px;border-radius:13px;box-shadow:0 3px 12px rgba(20,45,75,.035)}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"]{background:#fff;border:1px solid #e5edf6;border-radius:13px;padding:6px}
div.stButton>button,div.stDownloadButton>button{border-radius:9px;font-weight:650;border:1px solid #cbdcf0}
.stTabs [data-baseweb="tab-list"]{gap:8px}
.stTabs [data-baseweb="tab"]{border-radius:8px;padding:8px 14px}
.panel{background:#fff;border:1px solid #e2eaf4;border-radius:14px;padding:16px 18px;margin-bottom:10px}
.note{color:#64748b;font-size:13px}
.kicker{font-size:11px;letter-spacing:.08em;font-weight:800;color:#64809f;text-transform:uppercase}
</style>
""", unsafe_allow_html=True)

PAGES = {
    "OVERVIEW": ["Dashboard", "Machine Overview"],
    "MONITORING": ["Sensor Monitoring", "Failure Prediction", "Alert Center"],
    "ANALYTICS": ["Failure History", "Model Performance", "Explainable AI"],
    "MANAGEMENT": ["Maintenance Planner", "Reports & Settings"],
}
DESC = {
    "Dashboard":"A concise operating overview of the real MetroPT-3 compressor dataset.",
    "Machine Overview":"Machine context, dataset coverage and sensor reference guide.",
    "Sensor Monitoring":"Explore pressure, temperature, current and operating-state channels.",
    "Failure Prediction":"Run Isolation Forest anomaly detection on a reproducible sample of real sensor records.",
    "Alert Center":"Review unusual records, filter the queue and track follow-up status.",
    "Failure History":"Compare anomaly observations with the four documented air-leak event windows.",
    "Model Performance":"Review model diagnostics and event-window coverage without unsupported accuracy claims.",
    "Explainable AI":"Understand which channels contribute the largest statistical deviations.",
    "Maintenance Planner":"Create and track local maintenance follow-up tasks.",
    "Reports & Settings":"Export data, analysis and task reports; inspect dataset and project settings.",
}
SENSOR_INFO = {
    "TP2":"Compressor pressure (bar).", "TP3":"Pneumatic panel pressure (bar).", "H1":"Pressure signal associated with the cyclonic separator filter (bar).",
    "DV_pressure":"Pressure drop during air-dryer tower discharge (bar).", "Reservoirs":"Downstream reservoir pressure (bar).",
    "Oil_temperature":"Compressor oil temperature (°C).", "Motor_current":"One phase of the compressor motor current (A).",
    "COMP":"Compressor air-intake valve electrical state.", "DV_eletric":"Compressor outlet valve electrical state.",
    "Towers":"Air-dryer tower selection state.", "MPG":"Compressor load-start control signal.", "LPS":"Low-pressure switch signal.",
    "Pressure_switch":"Air-dryer discharge pressure switch.", "Oil_level":"Oil-level switch signal.", "Caudal_impulses":"Airflow pulse counter.",
}
TASK_FILE = ROOT / "data" / "maintenance_tasks.json"

@st.cache_data(show_spinner="Loading the MetroPT-3 dataset...")
def load_full_dataset(path_string, modified):
    return load_data(max_rows=None)


def fmt_num(v):
    return f"{int(v):,}" if pd.notna(v) else "—"


def chart_style(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=16,r=16,t=52,b=18), paper_bgcolor="white", plot_bgcolor="white", font=dict(color="#26364b"), hovermode="x unified", legend_title_text="")
    fig.update_xaxes(showgrid=True, gridcolor="#edf2f7", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#edf2f7", zeroline=False)
    return fig


def load_tasks():
    try:
        if TASK_FILE.exists():
            data = json.loads(TASK_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
    except Exception:
        pass
    return []


def save_tasks(tasks):
    TASK_FILE.parent.mkdir(parents=True, exist_ok=True)
    TASK_FILE.write_text(json.dumps(tasks, indent=2), encoding="utf-8")


def get_result():
    return st.session_state.get("model_result")


def add_download(label, frame, filename, key):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), file_name=filename, mime="text/csv", key=key)


def event_overlay(fig, events, xcol):
    for _, ev in events.iterrows():
        fig.add_vrect(x0=pd.Timestamp(ev["Start"]), x1=pd.Timestamp(ev["End"]), fillcolor="#f59e0b", opacity=.12, line_width=0, annotation_text=ev["Event"], annotation_position="top left")
    return fig

# Sidebar navigation
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "maintenance" not in st.session_state:
    st.session_state.maintenance = load_tasks()
if "resolved_alerts" not in st.session_state:
    st.session_state.resolved_alerts = set()
if "model_result" not in st.session_state:
    st.session_state.model_result = None

with st.sidebar:
    st.markdown("## ⚙️ MachineGuard")
    st.caption("PREDICTIVE MAINTENANCE WORKSPACE")
    st.divider()
    for group, pages in PAGES.items():
        st.caption(group)
        for item in pages:
            if st.button(("●  " if st.session_state.page == item else "○  ") + item,
                          key=f"nav_{item}", use_container_width=True,
                          type="primary" if st.session_state.page == item else "secondary"):
                st.session_state.page = item
                st.rerun()
    st.divider()
    st.caption("DATA SOURCE")
    st.markdown("**UCI MetroPT-3**")
    st.caption("Historical metro-train air-compressor telemetry")
    if st.button("↻ Refresh dataset", use_container_width=True):
        load_full_dataset.clear()
        st.session_state.model_result = None
        st.rerun()

# First-run convenience: extract the verified dataset archive bundled in data/raw.
# If the archive is absent (e.g. GitHub deployment), setup_data.py downloads the official UCI copy.
csv_path = find_csv()
bundled_archive = ROOT / "data" / "raw" / "metropt3_source.zip"
if csv_path is None and bundled_archive.exists() and zipfile.is_zipfile(bundled_archive):
    try:
        with zipfile.ZipFile(bundled_archive) as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise ValueError(f"Corrupt dataset archive member: {bad_member}")
            archive.extractall(ROOT / "data" / "raw")
        csv_path = find_csv()
    except Exception as exc:
        st.error(f"Bundled dataset could not be extracted: {exc}")
        st.stop()
if csv_path is None and not bundled_archive.exists():
    # Deployment fallback: fetch the documented public UCI archive on first launch.
    # The download is verified by setup_data.py before extraction.
    import subprocess
    with st.spinner("Preparing the public MetroPT-3 dataset for first launch. This one-time download may take several minutes..."):
        bootstrap = subprocess.run([sys.executable, str(ROOT / "setup_data.py")], cwd=ROOT, capture_output=True, text=True, timeout=900)
    csv_path = find_csv()
    if csv_path is None:
        st.title("MachineGuard")
        st.subheader("Predictive Maintenance Workspace")
        st.error("The real MetroPT-3 dataset could not be prepared automatically.")
        st.code((bootstrap.stdout or "")[-4000:] + (bootstrap.stderr or "")[-2000:])
        st.markdown("You can retry with `python setup_data.py` or download the [official UCI archive](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset).")
        st.stop()
if csv_path is None:
    st.title("MachineGuard")
    st.subheader("Predictive Maintenance Workspace")
    st.error("The dataset archive is present but no CSV was found after extraction. Please run `python setup_data.py`.")
    st.stop()

summary = data_summary(csv_path)
df = load_full_dataset(str(csv_path), csv_path.stat().st_mtime)
if df is None or df.empty:
    st.error("The CSV file exists but could not be read. Re-run `python setup_data.py` and verify the UCI archive.")
    st.stop()
num_cols = numeric_columns(df)
tcol = time_column(df)
page = st.session_state.page
st.title(page)
st.caption(DESC[page])

# Global sample used for charts only; model uses a selectable sample from actual rows.
plot_df = df.tail(min(12000, len(df))).copy()

if page == "Dashboard":
    result = get_result()
    anomalies = int(result["Anomaly Flag"].sum()) if result is not None else None
    c = st.columns(4)
    c[0].metric("Dataset records", fmt_num(len(df)), "Full CSV loaded")
    c[1].metric("Sensor channels", str(len(num_cols)), "Numeric source signals")
    c[2].metric("Documented events", "4", "UCI failure reports")
    c[3].metric("Flagged records", fmt_num(anomalies) if anomalies is not None else "Not run", "Current analysis sample")
    left, right = st.columns([1.7, 1])
    with left:
        st.subheader("Recent sensor behaviour")
        preferred = next((x for x in ["TP2", "TP3", "Oil_temperature", "Motor_current"] if x in num_cols), num_cols[0])
        channel = st.selectbox("Sensor channel", num_cols, index=num_cols.index(preferred), key="dash_sensor")
        chart = px.line(plot_df, x=tcol if tcol else plot_df.index, y=channel, title=f"{channel} · latest {len(plot_df):,} observations")
        st.plotly_chart(chart_style(chart, 370), use_container_width=True)
    with right:
        st.subheader("Dataset health")
        st.success("Real dataset loaded")
        st.write(f"**File:** `{summary['file']}`")
        st.write(f"**File size:** {summary['size_mb']:.1f} MB")
        st.write(f"**Time coverage:** {df[tcol].min():%d %b %Y} – {df[tcol].max():%d %b %Y}" if tcol else "**Time coverage:** unavailable")
        st.write("**Source:** UCI Machine Learning Repository")
        st.info("Anomaly scores are relative indicators of unusual behaviour, not calibrated failure probabilities.")
        if result is not None:
            st.metric("Analysis flag rate", f"{result['Anomaly Flag'].mean():.2%}")
        else:
            st.caption("Run analysis from Failure Prediction to populate anomaly summaries.")
    st.subheader("Recent readings")
    st.dataframe(plot_df.tail(12), use_container_width=True, hide_index=True)
    st.caption("Charts are visually downsampled for responsiveness; dataset record count reflects the full CSV.")

elif page == "Machine Overview":
    a, b = st.columns([.9, 1.3], gap="large")
    with a:
        image = ROOT / "assets" / "compressor_reference.png"
        if image.exists():
            st.image(str(image), use_container_width=True)
        st.markdown("#### Air Production Unit (APU)")
        st.write("MetroPT-3 records operating signals from an air compressor installed on a metro train.")
    with b:
        st.subheader("Dataset profile")
        c = st.columns(2)
        c[0].metric("Observations", fmt_num(len(df)))
        c[1].metric("Signals", str(len(num_cols)))
        c[0].metric("First timestamp", df[tcol].min().strftime("%d %b %Y") if tcol else "—")
        c[1].metric("Last timestamp", df[tcol].max().strftime("%d %b %Y") if tcol else "—")
        st.info("This is a historical real-world dataset case study. It is not connected to a live workshop machine.")
        st.markdown("**Source:** [UCI MetroPT-3 Dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) · CC BY 4.0")
    st.subheader("Sensor reference guide")
    guide = pd.DataFrame([{"Signal": c, "Description": SENSOR_INFO.get(c, "Source sensor or operating-state signal."), "Non-null readings": fmt_num(df[c].notna().sum())} for c in num_cols])
    st.dataframe(guide, use_container_width=True, hide_index=True)
    with st.expander("Inspect raw data sample"):
        st.dataframe(df.head(20), use_container_width=True, hide_index=True)

elif page == "Sensor Monitoring":
    a, b = st.columns([1.2, 1])
    with a:
        channel = st.selectbox("Choose sensor", num_cols, key="monitor_channel")
    with b:
        count = st.select_slider("Recent records to display", options=[500, 1000, 2500, 5000, 10000], value=2500)
    view = df.tail(min(int(count), len(df))).copy()
    series = view[[tcol, channel]].dropna() if tcol else view[[channel]].dropna()
    c = st.columns(4)
    vals = pd.to_numeric(series[channel], errors="coerce").dropna()
    c[0].metric("Latest reading", f"{vals.iloc[-1]:,.3f}" if len(vals) else "—")
    c[1].metric("Average", f"{vals.mean():,.3f}" if len(vals) else "—")
    c[2].metric("Minimum", f"{vals.min():,.3f}" if len(vals) else "—")
    c[3].metric("Maximum", f"{vals.max():,.3f}" if len(vals) else "—")
    st.subheader(f"{channel} trend")
    # Sample evenly to prevent overplotting and retain the overall trend.
    chart_data = series.iloc[::max(1, len(series)//2500)].copy()
    fig = px.line(chart_data, x=tcol if tcol else chart_data.index, y=channel, title=f"{channel} over selected recent observations")
    st.plotly_chart(chart_style(fig, 390), use_container_width=True)
    q1, med, q3 = vals.quantile(.25), vals.median(), vals.quantile(.75)
    lo, hi = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
    view["Statistical outlier screen"] = (view[channel] < lo) | (view[channel] > hi)
    st.caption("IQR markers are statistical screening flags, not confirmed faults or engineering alarm limits.")
    st.subheader("Readings table")
    st.dataframe(view[[c for c in [tcol, channel, "Statistical outlier screen"] if c in view]].tail(100), use_container_width=True, hide_index=True)
    add_download("Download selected sensor CSV", view[[c for c in [tcol, channel, "Statistical outlier screen"] if c in view]], f"{channel.lower()}_readings.csv", "sensor_export")

elif page == "Failure Prediction":
    st.warning("Isolation Forest detects unusual patterns. It does not produce a validated probability that a failure will occur.")
    max_sample = min(50000, len(df))
    default_sample = min(20000, max_sample)
    left, right = st.columns(2)
    with left:
        sample_size = st.slider("Records to analyse", min_value=min(1000, max_sample), max_value=max_sample, value=max(min(1000, max_sample), default_sample), step=1000 if max_sample >= 2000 else 1)
    with right:
        contamination = st.slider("Expected anomaly fraction", .01, .15, .03, .01, help="Model setting that controls the approximate share of records it flags.")
    st.caption("The analysis uses a reproducible, evenly spaced sample from the real dataset so it represents the full time span of the selected records.")
    if st.button("▶ Run anomaly detection", type="primary"):
        with st.spinner("Training Isolation Forest on real sensor observations..."):
            try:
                positions = np.linspace(0, len(df)-1, num=int(sample_size), dtype=int)
                subset = df.iloc[positions].copy().reset_index(drop=True)
                model, scored, features = fit_anomaly_model(subset, contamination=contamination)
                st.session_state.model_result = scored
                st.session_state.model_columns = features
                st.session_state.model_sample_size = len(scored)
                st.session_state.model_contamination = contamination
                st.session_state.resolved_alerts = set()
                st.success(f"Analysis complete: {int(scored['Anomaly Flag'].sum()):,} unusual records flagged for review.")
            except Exception as exc:
                st.error(f"Analysis could not complete: {exc}")
    result = get_result()
    if result is not None:
        flagged = result[result["Anomaly Flag"]].copy()
        c = st.columns(4)
        c[0].metric("Records scored", fmt_num(len(result)))
        c[1].metric("Flagged records", fmt_num(len(flagged)))
        c[2].metric("Flag rate", f"{result['Anomaly Flag'].mean():.2%}")
        c[3].metric("Numeric features", str(len(st.session_state.model_columns)))
        fig = px.scatter(result, x=tcol if tcol else result.index, y="Anomaly Score", color="Anomaly Flag", color_discrete_map={True:"#dc6b53",False:"#397fba"}, title="Anomaly score across analysed observations", render_mode="webgl")
        st.plotly_chart(chart_style(fig, 390), use_container_width=True)
        st.subheader("Highest-scoring unusual records")
        st.dataframe(flagged.sort_values("Anomaly Score", ascending=False).head(100), use_container_width=True, hide_index=True)
        add_download("Download full analysis results", result, "machineguard_anomaly_results.csv", "prediction_export")
    else:
        st.info("No analysis has been run yet. Choose a sample size and run anomaly detection to generate results.")

elif page == "Alert Center":
    result = get_result()
    if result is None:
        st.info("Run anomaly detection on the Failure Prediction page to populate this alert queue.")
    else:
        alerts = result[result["Anomaly Flag"]].copy().sort_values("Anomaly Score", ascending=False).reset_index(drop=True)
        if alerts.empty:
            st.success("No unusual records were flagged in the current analysis sample.")
        else:
            alerts["Alert ID"] = [f"MG-{i+1:04d}" for i in range(len(alerts))]
            high = alerts["Anomaly Score"].quantile(.90)
            mid = alerts["Anomaly Score"].quantile(.50)
            alerts["Review band"] = np.where(alerts["Anomaly Score"] >= high, "High", np.where(alerts["Anomaly Score"] >= mid, "Medium", "Low"))
            alerts["Status"] = ["Resolved" if aid in st.session_state.resolved_alerts else "Open" for aid in alerts["Alert ID"]]
            st.caption("Review bands are relative to this model run; they are not certified engineering severity levels.")
            a,b = st.columns(2)
            level = a.selectbox("Review band", ["All", "High", "Medium", "Low"])
            status = b.selectbox("Alert status", ["All", "Open", "Resolved"])
            show = alerts.copy()
            if level != "All": show = show[show["Review band"] == level]
            if status != "All": show = show[show["Status"] == status]
            c = st.columns(3)
            c[0].metric("Total alerts", fmt_num(len(alerts)))
            c[1].metric("Open", fmt_num((alerts["Status"] == "Open").sum()))
            c[2].metric("Resolved", fmt_num((alerts["Status"] == "Resolved").sum()))
            st.dataframe(show.head(500), use_container_width=True, hide_index=True)
            open_ids = alerts.loc[alerts["Status"] == "Open", "Alert ID"].tolist()
            if open_ids:
                selected = st.selectbox("Select alert to resolve", open_ids)
                if st.button("Mark selected alert as resolved"):
                    st.session_state.resolved_alerts.add(selected)
                    st.rerun()
            add_download("Export filtered alerts", show, "machineguard_alerts.csv", "alert_export")

elif page == "Failure History":
    events = documented_events()
    st.markdown("The UCI source documents four air-leak events. These are operator-reported event windows, not complete row-by-row fault labels.")
    c = st.columns(4)
    for i, (_, ev) in enumerate(events.iterrows()):
        c[i].metric(f"Event {i+1}", "Air leak", pd.to_datetime(ev["Start"]).strftime("%d %b %Y"))
    st.subheader("Documented event timeline")
    timeline = events.copy()
    timeline["Start"] = pd.to_datetime(timeline["Start"])
    timeline["End"] = pd.to_datetime(timeline["End"])
    fig = px.timeline(timeline, x_start="Start", x_end="End", y="Event", color="Reported severity", title="Operator-reported air-leak windows")
    st.plotly_chart(chart_style(fig, 320), use_container_width=True)
    st.dataframe(timeline, use_container_width=True, hide_index=True)
    if tcol:
        st.subheader("Sensor data with documented event windows")
        ch = next((x for x in ["TP2", "TP3", "Oil_temperature", "Motor_current"] if x in num_cols), num_cols[0])
        sensor = st.selectbox("Channel for event overlay", num_cols, index=num_cols.index(ch), key="history_channel")
        view = df.tail(min(50000, len(df))).copy()
        fig2 = px.line(view.iloc[::max(1,len(view)//5000)], x=tcol, y=sensor, title=f"{sensor} · recent dataset context")
        # Add event markers only when they intersect the plotted date range.
        for _, ev in events.iterrows():
            start, end = pd.Timestamp(ev["Start"]), pd.Timestamp(ev["End"])
            if end >= view[tcol].min() and start <= view[tcol].max():
                fig2.add_vrect(x0=start, x1=end, fillcolor="#f59e0b", opacity=.15, line_width=0)
        st.plotly_chart(chart_style(fig2, 350), use_container_width=True)
    st.info("Event-window dates are from the UCI failure reports. The dataset is not fully labelled at every timestamp; do not interpret event-window overlap as a complete supervised ground truth.")

elif page == "Model Performance":
    result = get_result()
    if result is None:
        st.info("Run anomaly detection from Failure Prediction to view model diagnostics.")
    else:
        n, k = len(result), int(result["Anomaly Flag"].sum())
        c = st.columns(4)
        c[0].metric("Scored records", fmt_num(n))
        c[1].metric("Flagged", fmt_num(k))
        c[2].metric("Not flagged", fmt_num(n-k))
        c[3].metric("Flag rate", f"{k/n:.2%}" if n else "—")
        a,b = st.columns(2)
        with a:
            hist = px.histogram(result, x="Anomaly Score", color="Anomaly Flag", nbins=45, barmode="overlay", title="Anomaly score distribution", color_discrete_map={True:"#dc6b53",False:"#397fba"})
            st.plotly_chart(chart_style(hist, 340), use_container_width=True)
        with b:
            pie = px.pie(names=["Flagged", "Not flagged"], values=[k,n-k], hole=.58, title="Share of records flagged")
            st.plotly_chart(chart_style(pie, 340), use_container_width=True)
        st.subheader("Documented-event review")
        events = documented_events()
        if tcol and tcol in result:
            rows=[]
            for _, ev in events.iterrows():
                start,end=pd.Timestamp(ev["Start"]),pd.Timestamp(ev["End"])
                inside=result[(result[tcol]>=start)&(result[tcol]<=end)]
                rows.append({"Event":ev["Event"],"Sampled records in window":len(inside),"Flagged in window":int(inside["Anomaly Flag"].sum()) if len(inside) else 0,"Window flag rate":f"{inside['Anomaly Flag'].mean():.1%}" if len(inside) else "No sampled rows"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.warning("This is a descriptive anomaly-detector diagnostic, not validated model accuracy. The source provides four event reports but not complete timestamp-level normal/failure labels. Accuracy, precision, recall and F1 are therefore not claimed.")
        st.subheader("Baseline and alternative detector comparison")
        st.caption("Compares unusual-record rates on a reproducible sample. These are unsupervised diagnostics, not labelled fault-classification scores.")
        if st.button("Run method comparison", key="compare_methods"):
            try:
                comparison, _ = compare_detectors(df.iloc[np.linspace(0, len(df)-1, min(12000,len(df)), dtype=int)], contamination=st.session_state.get("model_contamination", .03))
                st.session_state.method_comparison = comparison
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")
        if "method_comparison" in st.session_state:
            st.dataframe(st.session_state.method_comparison, use_container_width=True, hide_index=True)
            add_download("Download method comparison", st.session_state.method_comparison, "method_comparison.csv", "method_comparison_export")
        st.markdown("**Primary model:** Isolation Forest · **Scaling:** RobustScaler · **Imputation:** median · **Random state:** 42")
        st.markdown("**Configured contamination:** {:.0%}".format(st.session_state.get("model_contamination", .03)))

elif page == "Explainable AI":
    result = get_result()
    source = result if result is not None else df.tail(min(50000, len(df)))
    columns = st.session_state.get("model_columns", num_cols)
    st.info("This page uses interpretable statistical deviation (distance from median scaled by IQR). It is a diagnostic explanation, not SHAP and not a causal explanation.")
    ranks = feature_deviation(source, columns).head(12).sort_values()
    if not ranks.empty:
        fig = px.bar(x=ranks.values, y=ranks.index, orientation="h", labels={"x":"Mean absolute IQR-scaled deviation", "y":"Sensor channel"}, title="Channels with larger deviations", color=ranks.values, color_continuous_scale="Blues")
        st.plotly_chart(chart_style(fig, 430), use_container_width=True)
        st.subheader("Channel reference statistics")
        base = df[columns].median(numeric_only=True)
        spread = (df[columns].quantile(.75)-df[columns].quantile(.25))
        stats = pd.DataFrame({"Median":base,"Interquartile range":spread,"Deviation score":feature_deviation(source,columns)}).sort_values("Deviation score",ascending=False)
        st.dataframe(stats, use_container_width=True)
    if result is not None and result["Anomaly Flag"].any():
        st.subheader("Inspect one unusual record")
        flagged = result[result["Anomaly Flag"]].sort_values("Anomaly Score",ascending=False)
        idx = st.selectbox("Choose record", flagged.index.tolist(), format_func=lambda x:f"Sample row {x} · score {flagged.loc[x,'Anomaly Score']:.4f}")
        row = flagged.loc[idx, columns]
        med = source[columns].median(numeric_only=True)
        comp = pd.DataFrame({"Observed value":row,"Sample median":med,"Absolute difference":(row-med).abs()})
        st.dataframe(comp.sort_values("Absolute difference",ascending=False), use_container_width=True)
    else:
        st.caption("Run anomaly detection to inspect a specific unusual record.")

elif page == "Maintenance Planner":
    st.markdown("Create follow-up tasks based on engineering review. Tasks are saved locally in this project folder.")
    st.subheader("Technician-capacity inspection simulation")
    scored_for_plan = get_result()
    if scored_for_plan is not None:
        hours = st.slider("Available technician hours for this planning window", 1, 40, 8, key="planner_hours")
        minutes = st.select_slider("Minutes per inspection", options=[15, 30, 45, 60, 90], value=30, key="planner_minutes")
        schedule, totals = build_inspection_schedule(scored_for_plan, hours, minutes)
        m1,m2,m3=st.columns(3)
        m1.metric("Inspection capacity", totals["capacity"])
        m2.metric("Planned reviews", totals["scheduled"])
        m3.metric("Unscheduled alerts", totals["unscheduled"])
        if not schedule.empty:
            st.dataframe(schedule, use_container_width=True, hide_index=True)
            add_download("Download inspection schedule", schedule, "inspection_schedule.csv", "inspection_schedule_export")
        st.caption("This is a transparent capacity simulation over anomaly observations, not a clinically or operationally validated fault-prevention schedule.")
    else:
        st.info("Run anomaly detection first to simulate inspection capacity and missed-alert trade-offs.")
    with st.form("maintenance_form", clear_on_submit=True):
        task = st.text_input("Maintenance action", placeholder="Inspect compressor air connections")
        due = st.date_input("Suggested due date", value=date.today())
        priority = st.selectbox("Priority", ["High", "Medium", "Low"])
        linked = st.text_input("Related alert ID (optional)", placeholder="MG-0001")
        notes = st.text_area("Notes", placeholder="Inspection notes and next steps")
        submit = st.form_submit_button("＋ Add maintenance task", type="primary")
        if submit:
            if not task.strip():
                st.error("Enter a maintenance action before saving.")
            else:
                tasks = st.session_state.maintenance
                tasks.append({"ID":f"TASK-{datetime.now().strftime('%y%m%d%H%M%S')}","Action":task.strip(),"Due date":str(due),"Priority":priority,"Related alert":linked.strip(),"Status":"Pending","Notes":notes.strip()})
                save_tasks(tasks)
                st.success("Task saved locally.")
                st.rerun()
    tasks = st.session_state.maintenance
    if tasks:
        st.subheader("Maintenance task tracker")
        for i, item in enumerate(tasks):
            with st.container(border=True):
                left,right = st.columns([3,1])
                left.markdown(f"**{item['ID']} · {item['Action']}**")
                left.caption(f"Due {item['Due date']} · {item['Priority']} priority · Alert: {item.get('Related alert') or 'Not linked'}")
                if item.get("Notes"):
                    left.write(item["Notes"])
                status_options = ["Pending", "In Progress", "Completed"]
                with right:
                    status = st.selectbox("Status", status_options, index=status_options.index(item.get("Status","Pending")), key=f"task_{i}")
                    if status != item.get("Status"):
                        item["Status"] = status
                        save_tasks(tasks)
                        st.rerun()
        add_download("Export maintenance tasks", pd.DataFrame(tasks), "machineguard_maintenance_tasks.csv", "tasks_export")
        if st.button("Clear all maintenance tasks"):
            st.session_state.maintenance = []
            save_tasks([])
            st.rerun()
    else:
        st.info("No maintenance tasks yet. Add your first task using the form above.")

elif page == "Reports & Settings":
    st.subheader("Report exports")
    left,right = st.columns(2)
    with left:
        st.markdown("**Full dataset export**")
        st.caption("The dataset is large. Exporting the entire CSV can take time; use the filtered preview export for a smaller file.")
        if st.button("Prepare recent 50,000-row export"):
            st.session_state.export_recent = df.tail(min(50000,len(df))).copy()
        if "export_recent" in st.session_state:
            add_download("Download recent dataset CSV", st.session_state.export_recent, "metropt3_recent_50000.csv", "recent_export")
    with right:
        st.markdown("**Analysis export")
        result = get_result()
        if result is not None:
            add_download("Download anomaly report CSV", result, "machineguard_anomaly_report.csv", "report_export")
        else:
            st.info("Run Failure Prediction to enable anomaly report export.")
    st.divider()
    st.subheader("Dataset information")
    c = st.columns(4)
    c[0].metric("Rows", fmt_num(len(df)))
    c[1].metric("Columns", str(len(df.columns)))
    c[2].metric("Numeric signals", str(len(num_cols)))
    c[3].metric("CSV size", f"{summary['size_mb']:.1f} MB")
    st.write(f"**Loaded file:** `{summary['file']}`")
    st.markdown("**Source:** [UCI MetroPT-3 Dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) · [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/)")
    st.markdown("**Citation:** Davari, N., Veloso, B., Ribeiro, R., & Gama, J. (2021). *MetroPT-3 Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R.")
    st.subheader("Project settings and limitations")
    st.write("- Full CSV is loaded; charts use a recent or evenly spaced subset to remain responsive.")
    st.write("- Model analysis uses a reproducible sample of actual dataset records.")
    st.write("- Isolation Forest scores are not failure probabilities or remaining-useful-life estimates.")
    st.write("- Four operator-reported air-leak windows are available; full row-level labels are not.")
    st.write("- Maintenance tasks persist locally in `data/maintenance_tasks.json`.")
    st.write("- This case study uses metro-train compressor data, not a live workshop machine.")

st.divider()
st.caption("MachineGuard · Educational predictive-maintenance case study · UCI MetroPT-3 historical data · Offline replay only · Not a live monitoring system")
