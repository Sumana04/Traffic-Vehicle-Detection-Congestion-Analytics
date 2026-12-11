import streamlit as st
from pathlib import Path
import time

# PAGE SETUP
st.set_page_config(page_title="Traffic Congestion Analytics", page_icon="🚦", layout="wide")

BASE = Path(__file__).resolve().parent
VIDEO_DIR = BASE / "data" / "videos"
OUTPUT_DIR = BASE / "outputs"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# THEME
st.markdown("""
<style>
.stApp {
    background: #FFF8F5;
    color: #59445F;
    font-family: Segoe UI, Arial;
}
.block-container {max-width: 1400px; padding-top: 2rem;}

h1,h2,h3,h4,h5,h6 {color: #684477 !important;}

p,label,li,span,
[data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"],
[data-testid="stCaptionContainer"] {
    color: #59445F !important;
}

.main-header {
    background: linear-gradient(120deg,#C69AD2,#E5B6CE);
    padding: 28px;
    border-radius: 16px;
    margin-bottom: 20px;
}
.main-header h1,.main-header p {color: white !important;}

.stButton button {
    background: #C69AD2 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 44px;
    font-weight: 600;
}
.stButton button p,.stButton button span {color: white !important;}
.stButton button:hover {background: #B783C5 !important;}

[data-testid="stFileUploader"] {
    background: #F8EDF7;
    border: 1px solid #EBD8EA;
    border-radius: 14px;
    padding: 18px;
}
[data-testid="stFileUploader"] * {color: #59445F !important;}
[data-testid="stFileUploader"] section {
    background: #FFF8FC;
    border-radius: 10px;
}
[data-testid="stFileUploader"] button {
    background: #D8B5DE !important;
    color: white !important;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #EBDDEC;
    border-radius: 13px;
    padding: 16px;
}
[data-testid="stMetric"] * {color: #684477 !important;}

.success-message {
    background: #E8F5E9;
    color: #52745B !important;
    border: 1px solid #CDE8D1;
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 16px;
    margin: 12px 0;
}

.info-message {
    background: #F3EAF5;
    color: #684477 !important;
    border: 1px solid #EBDDEC;
    border-radius: 10px;
    padding: 12px 16px;
    margin: 10px 0;
}

[data-testid="stAlert"] {
    background: #F3EAF5 !important;
    border-radius: 10px;
}
[data-testid="stAlert"] * {color: #59445F !important;}

[data-testid="stProgress"] > div {background: #F0E4F0;}
[data-testid="stProgress"] > div > div {background: #A9D8CA;}

.stDownloadButton button {
    background: #E5B6CE !important;
    color: white !important;
    border: none !important;
    border-radius: 9px;
}
.stDownloadButton button p {color: white !important;}

[data-testid="stVideo"] {border-radius: 14px; overflow: hidden;}
hr {border-color: #EBDDEC !important;}

.footer {
    text-align: center;
    color: #684477 !important;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown("""
<div class="main-header">
    <h1>🚦 Traffic Vehicle Detection & Congestion Analytics</h1>
    <p>AI-powered vehicle detection, tracking and traffic monitoring</p>
</div>
""", unsafe_allow_html=True)

# NAVIGATION
st.subheader("Dashboard Navigation")
a, b = st.columns(2)

with a:
    if st.button("📊 View Analysis Results", use_container_width=True):
        st.switch_page("pages/results.py")

with b:
    if st.button("🤖 AI Traffic Report", use_container_width=True):
        st.switch_page("pages/ai_report.py")

st.divider()

# VIDEO UPLOAD
st.subheader("Upload Traffic Video")

video = st.file_uploader(
    "Choose a traffic video",
    type=["mp4", "avi", "mov", "mkv"]
)

if video:
    st.markdown(
        '<div class="success-message">✓ Video uploaded successfully!</div>',
        unsafe_allow_html=True
    )
    st.video(video)

    a, b = st.columns(2)
    a.metric("File Name", video.name)
    b.metric("File Size", f"{video.size / (1024*1024):.2f} MB")

    if st.button("Analyse Traffic Video", use_container_width=True):
        path = VIDEO_DIR / video.name
        path.write_bytes(video.getbuffer())

        st.session_state["analysis_complete"] = False
        progress = st.progress(0)
        status = st.empty()

        try:
            from track_vehicles import track_vehicles

            def update_progress(value):
                value = min(int(value * 100), 100)
                progress.progress(value)
                status.markdown(
                    f'<div class="info-message">Processing video: {value}%</div>',
                    unsafe_allow_html=True
                )

            status.markdown(
                '<div class="info-message">Loading YOLO model and tracking vehicles...</div>',
                unsafe_allow_html=True
            )

            results = track_vehicles(path, progress_callback=update_progress)

            progress.progress(100)
            status.markdown(
                '<div class="success-message">✓ Video analysis completed!</div>',
                unsafe_allow_html=True
            )

            st.session_state["analysis_complete"] = True
            st.session_state["analysis_results"] = results

            st.markdown(
                f'<div class="success-message">Total vehicles counted: {results["total"]}</div>',
                unsafe_allow_html=True
            )

            time.sleep(1)
            st.switch_page("pages/results.py")

        except Exception as error:
            status.markdown(
                f'<div class="info-message">Video analysis failed: {error}</div>',
                unsafe_allow_html=True
            )

# PREVIOUS ANALYSIS
if st.session_state.get("analysis_complete", False):
    st.divider()
    st.subheader("Previous Analysis")

    st.markdown(
        '<div class="success-message">Latest video analysis is completed.</div>',
        unsafe_allow_html=True
    )

    if st.button("Open Latest Analysis Results", use_container_width=True):
        st.switch_page("pages/results.py")

# FOOTER
st.divider()
st.markdown("""
<div class="footer">
    Traffic analytics powered by YOLO11, OpenCV, ByteTrack and Streamlit.
</div>
""", unsafe_allow_html=True)
