import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import sys

st.set_page_config(page_title="Traffic Analysis Results", page_icon="📊", layout="wide")

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "outputs"
sys.path.insert(0, str(BASE / "src"))

from accuracy_analysis import calculate_accuracy

EVENTS, COUNTS = OUT / "vehicle_events.csv", OUT / "vehicle_counts.csv"
VIDEO, REPORT = OUT / "vehicle_counting.mp4", OUT / "ai_traffic_report.txt"
FIVE = OUT / "test_run_results.csv"

VEHICLES = ["Car", "Motorcycle", "Bus", "Truck"]
COLORS = ["#8054A8", "#42B8AD", "#E99AB5", "#A9C9EA"]
PURPLE, TEAL, PINK = COLORS[:3]

# THEME
st.markdown("""
<style>
.stApp {background:#F3ECFA;color:#684B7E;font-family:Segoe UI,Arial}
.block-container {max-width:1450px;padding-top:2rem}
h1,h2,h3,h4,h5,h6 {color:#8054A8!important}
p,label,li,[data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"],[data-testid="stCaptionContainer"] {
    color:#684B7E!important
}
.main-header {
    background:linear-gradient(120deg,#8054A8,#A77BC8);
    padding:25px;border-radius:16px;margin-bottom:20px
}
.main-header h1,.main-header p {color:white!important}
.stButton button {
    background:#42B8AD!important;color:white!important;
    border:1px solid #42B8AD!important;border-radius:10px;
    min-height:44px;font-weight:650
}
.stButton button p,.stButton button span {color:white!important}
.stButton button:hover {background:#299E95!important}
[data-testid="stMetric"] {
    background:white;border:1px solid #E2D4EF;
    border-radius:12px;padding:15px
}
[data-testid="stMetric"] * {color:#8054A8!important}
[data-testid="stPlotlyChart"],[data-testid="stDataFrame"] {
    background:white;border-radius:12px;padding:8px
}
[data-testid="stAlert"] {background:#E8DDF4;border-radius:10px}
[data-testid="stAlert"] * {color:#684B7E!important}
.stDownloadButton button {
    background:#E99AB5!important;color:white!important;
    border:1px solid #E99AB5!important;border-radius:9px
}
.stDownloadButton button p {color:white!important}
hr {border-color:#DCCCEB!important}
</style>
""", unsafe_allow_html=True)

# REUSABLE FUNCTIONS
@st.cache_data
def load(path):
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except Exception:
        return pd.DataFrame()

def show_chart(fig):
    axis_style = dict(
        showline=True, linecolor="#444444", linewidth=2,
        mirror=True, showgrid=True, gridcolor="#E0E0E0",
        title_font=dict(color="black"),
        tickfont=dict(color="black"),
        zerolinecolor="#444444"
    )
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color="black", size=13),
        title_font=dict(color="black", size=19),
        colorway=COLORS,
        legend=dict(font=dict(color="black")),
        hoverlabel=dict(bgcolor="white", font=dict(color="black")),
        xaxis=axis_style, yaxis=axis_style
    )
    fig.update_traces(textfont=dict(color="black"))
    for trace in fig.data:
        if trace.type == "pie":
            trace.insidetextfont = dict(color="black")
            trace.outsidetextfont = dict(color="black")
    st.plotly_chart(fig, use_container_width=True)

def show_metrics(items):
    cols = st.columns(len(items))
    for col, (name, value) in zip(cols, items):
        col.metric(name, value)

def show_download(path, label, filename, mime="text/csv"):
    if path.exists():
        st.download_button(label, path.read_bytes(), filename, mime)

def show_table(df):
    st.dataframe(df, use_container_width=True, hide_index=True)

# LOAD DATA
events, counts = load(EVENTS), load(COUNTS)

st.markdown("""
<div class="main-header">
<h1>📊 Traffic Vehicle Detection & Congestion Analytics</h1>
<p>Vehicle detection, traffic volume, direction and congestion insights</p>
</div>
""", unsafe_allow_html=True)

if events.empty and counts.empty and not VIDEO.exists():
    st.warning("No video analysis found. Please analyse a traffic video first.")
    if st.button("Go to Home"):
        st.switch_page("app.py")
    st.stop()

# VEHICLE COUNTS
vehicle_counts = dict.fromkeys(VEHICLES, 0)

if not counts.empty:
    if {"Vehicle Type", "Count"}.issubset(counts.columns):
        for v in VEHICLES:
            rows = counts[counts["Vehicle Type"].astype(str).str.lower().str.strip() == v.lower()]
            vehicle_counts[v] = int(pd.to_numeric(rows["Count"], errors="coerce").fillna(0).sum())
    else:
        for v in VEHICLES:
            if v in counts.columns:
                n = pd.to_numeric(counts[v].iloc[0], errors="coerce")
                vehicle_counts[v] = int(n) if pd.notna(n) else 0

if sum(vehicle_counts.values()) == 0 and "Vehicle Type" in events.columns:
    aliases = {"car":"Car", "motorcycle":"Motorcycle", "motorbike":"Motorcycle",
               "bus":"Bus", "truck":"Truck"}
    for v in events["Vehicle Type"].astype(str):
        name = aliases.get(v.strip().lower())
        if name:
            vehicle_counts[name] += 1

total = sum(vehicle_counts.values())
congestion = "LOW" if total <= 5 else "MEDIUM" if total <= 15 else "HIGH"

# TIME DATA
time_df = pd.DataFrame()
if "Video Time (seconds)" in events.columns:
    time_df = events.copy()
    time_df["Video Time (seconds)"] = pd.to_numeric(
        time_df["Video Time (seconds)"], errors="coerce")
    time_df = time_df.dropna(subset=["Video Time (seconds)"])
    if not time_df.empty:
        time_df["Time Interval"] = (time_df["Video Time (seconds)"] // 10 * 10).astype(int)
        time_df["Interval Label"] = (
            time_df["Time Interval"].astype(str) + "-" +
            (time_df["Time Interval"] + 10).astype(str) + " sec")

# NAVIGATION
SECTIONS = [
    "Overview", "Processed Video", "Vehicle Analysis",
    "Single Video Accuracy", "Five-Video Accuracy",
    "Traffic Volume", "Peak Traffic", "Direction Analysis",
    "Congestion Analysis", "AI Traffic Report"
]

if "active_section" not in st.session_state:
    st.session_state.active_section = "Overview"

def select_section(section):
    st.session_state.active_section = section

st.subheader("Select Analysis")
for start in range(0, len(SECTIONS), 5):
    cols = st.columns(5)
    for col, section in zip(cols, SECTIONS[start:start+5]):
        with col:
            st.button(section, key="nav_"+section,
                      on_click=select_section, args=(section,))

st.divider()
active = st.session_state.active_section
st.header(active)

# OVERVIEW
if active == "Overview":
    show_metrics([
        ("Total Vehicles", total),
        ("Traffic Congestion", congestion),
        ("Vehicle Categories", sum(v > 0 for v in vehicle_counts.values()))
    ])
    st.subheader("Vehicle Count Summary")
    show_metrics([(v+"s", vehicle_counts[v]) for v in VEHICLES])
    st.markdown("""
    <div style="background:#E8DDF4;color:#684B7E;padding:12px 16px;
                border-radius:10px;border:1px solid #DCCCEB;margin-top:10px;">
        Select a button above to view detailed traffic results.
    </div>
    """, unsafe_allow_html=True)

# PROCESSED VIDEO
elif active == "Processed Video":
    if VIDEO.exists():
        st.video(str(VIDEO))
        show_download(VIDEO, "Download Processed Video",
                      "traffic_analysis_video.mp4", "video/mp4")
    else:
        st.info("Processed video is not available.")

# VEHICLE ANALYSIS
elif active == "Vehicle Analysis":
    df = pd.DataFrame({"Vehicle Type": VEHICLES,
                       "Count": [vehicle_counts[v] for v in VEHICLES]})
    a, b = st.columns(2)
    with a:
        show_chart(px.bar(df, x="Vehicle Type", y="Count",
                          color="Vehicle Type", text="Count",
                          title="Vehicle Count by Type",
                          color_discrete_sequence=COLORS))
    with b:
        show_chart(px.pie(df, names="Vehicle Type", values="Count",
                          hole=.4, title="Vehicle Distribution",
                          color_discrete_sequence=COLORS))
    show_table(df)

# SINGLE VIDEO ACCURACY
elif active == "Single Video Accuracy":
    try:
        df, overall, manual, automatic = calculate_accuracy()
        show_metrics([
            ("Overall Count Agreement", f"{overall:.2f}%"),
            ("Manual Count", manual), ("YOLO Count", automatic)
        ])
        comparison = df[["Vehicle Type", "Manual Count", "YOLO Count"]].melt(
            id_vars="Vehicle Type", var_name="Counting Method",
            value_name="Vehicle Count")
        show_chart(px.bar(comparison, x="Vehicle Type", y="Vehicle Count",
                          color="Counting Method", barmode="group",
                          title="Manual vs Automatic Vehicle Count",
                          color_discrete_sequence=[PURPLE, TEAL]))
        show_chart(px.bar(df, x="Vehicle Type", y="Accuracy (%)",
                          text="Accuracy (%)", range_y=[0, 100],
                          title="Accuracy by Vehicle Type",
                          color_discrete_sequence=[PINK]))
        show_table(df)
        show_download(OUT / "accuracy_results.csv",
                      "Download Accuracy Results", "accuracy_results.csv")
        if manual == 0:
            st.warning("Manual vehicle count is zero.")
        st.caption("Count agreement is not object-detection precision, recall or tracking accuracy.")
    except Exception as e:
        st.error(f"Accuracy analysis error: {e}")

# FIVE-VIDEO YOLO VEHICLE COMPARISON
elif active == "Five-Video Accuracy":
    df = load(FIVE)

    if not df.empty and "Video Name" in df.columns:
        available = [v for v in VEHICLES if v in df.columns]

        if available:
            for v in available:
                df[v] = pd.to_numeric(df[v], errors="coerce").fillna(0)

            df["Total Vehicles"] = df[available].sum(axis=1)

            show_metrics([
                ("Videos Tested", len(df)),
                ("Total Vehicles", int(df["Total Vehicles"].sum())),
                ("Busiest Video", str(df.loc[df["Total Vehicles"].idxmax(), "Video Name"]))
            ])

            comparison = df.melt(
                id_vars="Video Name",
                value_vars=available,
                var_name="Vehicle Type",
                value_name="Vehicle Count"
            )

            show_chart(px.bar(
                comparison,
                x="Video Name",
                y="Vehicle Count",
                color="Vehicle Type",
                barmode="group",
                text="Vehicle Count",
                title="YOLO Vehicle Count Comparison for Five Videos",
                color_discrete_sequence=COLORS
            ))

            show_chart(px.bar(
                df,
                x="Video Name",
                y="Total Vehicles",
                text="Total Vehicles",
                title="Total Vehicles Detected in Each Video",
                color_discrete_sequence=[TEAL]
            ))

            show_table(df)
            show_download(FIVE, "Download Five-Video Vehicle Results",
                          "test_run_results.csv")
        else:
            st.warning("Vehicle count columns are missing from test_run_results.csv.")
    else:
        st.warning("Run python test_all_videos.py first.")

# TRAFFIC VOLUME
elif active == "Traffic Volume":
    if not time_df.empty:
        volume = time_df.groupby(
            ["Time Interval", "Interval Label"]).size().reset_index(name="Vehicle Count")
        volume = volume.sort_values("Time Interval")
        busiest = volume.loc[volume["Vehicle Count"].idxmax()]
        show_metrics([
            ("Busiest Interval", busiest["Interval Label"]),
            ("Vehicles in Interval", int(busiest["Vehicle Count"]))
        ])
        show_chart(px.bar(volume, x="Interval Label", y="Vehicle Count",
                          text="Vehicle Count", title="Traffic Volume Every 10 Seconds",
                          color_discrete_sequence=[TEAL]))
        show_table(volume)
    else:
        st.info("Traffic volume data is unavailable.")

# PEAK TRAFFIC
elif active == "Peak Traffic":
    if not time_df.empty and "Vehicle Type" in time_df.columns:
        peak = time_df.copy()
        peak["Vehicle Type"] = peak["Vehicle Type"].astype(str).str.strip().str.title()
        peak = peak[peak["Vehicle Type"].isin(VEHICLES)]

        if not peak.empty:
            grouped = peak.groupby(
                ["Time Interval", "Interval Label", "Vehicle Type"]
            ).size().reset_index(name="Vehicle Count")

            cols = st.columns(4)
            for col, v in zip(cols, VEHICLES):
                data = grouped[grouped["Vehicle Type"] == v]
                with col:
                    if not data.empty:
                        row = data.loc[data["Vehicle Count"].idxmax()]
                        st.metric(v + " Peak", int(row["Vehicle Count"]))
                        st.caption(row["Interval Label"])
                    else:
                        st.metric(v + " Peak", "No data")

            show_chart(px.bar(grouped, x="Interval Label", y="Vehicle Count",
                              color="Vehicle Type", barmode="group",
                              title="Vehicle-Type-Wise Traffic Volume",
                              color_discrete_sequence=COLORS))
            show_table(grouped.sort_values(
                "Vehicle Count", ascending=False
            ).groupby("Vehicle Type").head(1).sort_values("Vehicle Type"))
        else:
            st.info("No recognised vehicle categories found.")
    else:
        st.info("Peak traffic data is unavailable.")

# DIRECTION ANALYSIS
elif active == "Direction Analysis":
    if "Direction" in events.columns:
        direction = events["Direction"].astype(str).str.strip().str.upper()
        direction = direction[direction.isin(["UP", "DOWN"])].value_counts()
        up, down = int(direction.get("UP", 0)), int(direction.get("DOWN", 0))
        show_metrics([("UP Direction", up), ("DOWN Direction", down)])

        if up + down:
            df = pd.DataFrame({"Direction": ["UP", "DOWN"],
                               "Vehicle Count": [up, down]})
            a, b = st.columns(2)
            with a:
                show_chart(px.bar(df, x="Direction", y="Vehicle Count",
                                  text="Vehicle Count", title="Vehicle Direction Count",
                                  color_discrete_sequence=[TEAL]))
            with b:
                show_chart(px.pie(df, names="Direction", values="Vehicle Count",
                                  hole=.4, title="Direction Distribution",
                                  color_discrete_sequence=[PURPLE, PINK]))
            show_table(df)
        else:
            st.info("No UP or DOWN direction records found.")
    else:
        st.info("Vehicle direction data is unavailable.")

# CONGESTION ANALYSIS
elif active == "Congestion Analysis":
    show_metrics([("Estimated Congestion", congestion), ("Total Vehicles", total)])
    messages = {
        "LOW": ("success", "Low traffic based on the current vehicle-count threshold."),
        "MEDIUM": ("warning", "Medium traffic based on the current vehicle-count threshold."),
        "HIGH": ("error", "High traffic based on the current vehicle-count threshold.")
    }
    kind, message = messages[congestion]
    getattr(st, kind)(message)
    st.caption("This is a preliminary estimate based on total vehicle counts, not a validated road-occupancy or traffic-speed measurement.")

# AI REPORT
elif active == "AI Traffic Report":
    if REPORT.exists():
        report = REPORT.read_text(encoding="utf-8")
        st.markdown(report)
        st.download_button("Download AI Traffic Report", report,
                           "AI_Traffic_Report.txt", "text/plain")
    else:
        st.info("AI traffic report has not been generated yet.")

    if st.button("Generate / View AI Traffic Report"):
        st.switch_page("pages/ai_report.py")

# HOME
st.divider()
if st.button("🏠 Back to Home"):
    st.switch_page("app.py")

