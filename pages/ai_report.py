
import streamlit as st
import pandas as pd
from pathlib import Path
from google import genai
import tomllib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Traffic Report",
    page_icon="🤖",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

COUNTS_FILE = OUTPUT_DIR / "vehicle_counts.csv"
EVENTS_FILE = OUTPUT_DIR / "vehicle_events.csv"
REPORT_FILE = OUTPUT_DIR / "ai_traffic_report.txt"


# --------------------------------------------------
# LOAD GEMINI API KEY
# --------------------------------------------------

def get_api_key():

    try:
        return st.secrets["GEMINI_API_KEY"]

    except Exception:
        secrets_file = BASE_DIR / ".streamlit" / "secrets.toml"

        if secrets_file.exists():
            with open(secrets_file, "rb") as file:
                secrets = tomllib.load(file)

            return secrets.get("GEMINI_API_KEY")

        return None


# --------------------------------------------------
# GENERATE AI REPORT
# --------------------------------------------------

def generate_report():

    if not COUNTS_FILE.exists() or not EVENTS_FILE.exists():
        st.error("Vehicle analysis files are missing. Analyse a video first.")
        return None

    counts_df = pd.read_csv(COUNTS_FILE)
    events_df = pd.read_csv(EVENTS_FILE)

    if events_df.empty:
        st.warning("No vehicle crossing records are available.")
        return None

    events_df["Video Time (seconds)"] = pd.to_numeric(
        events_df["Video Time (seconds)"],
        errors="coerce"
    )

    events_df = events_df.dropna(
        subset=["Video Time (seconds)"]
    )

    if events_df.empty:
        st.warning("No valid vehicle event timestamps were found.")
        return None

    total_vehicles = int(counts_df["Count"].sum())

    vehicle_types = events_df.groupby(
        "Vehicle Type"
    ).size().to_dict()

    directions = events_df.groupby(
        "Direction"
    ).size().to_dict()

    events_df["Time Interval"] = (
        events_df["Video Time (seconds)"] // 10
    ) * 10

    traffic_volume = events_df.groupby(
        "Time Interval"
    ).size()

    peak_time = int(traffic_volume.idxmax())
    peak_count = int(traffic_volume.max())

    prompt = f"""
    You are a professional traffic analytics assistant.

    Prepare a detailed traffic analysis report based only
    on the following video analysis data.

    Total Vehicles: {total_vehicles}

    Vehicle Type Distribution:
    {vehicle_types}

    Vehicle Direction Analysis:
    {directions}

    Peak Traffic Interval:
    {peak_time} to {peak_time + 10} seconds

    Vehicles During Peak Interval:
    {peak_count}

    Prepare the report using these headings:

    1. Traffic Overview
    2. Vehicle Type Distribution
    3. Traffic Volume Analysis
    4. Peak Traffic Analysis
    5. Vehicle Direction Analysis
    6. Congestion Observations
    7. Recommendations for Traffic Police
    8. Conclusion

    Important:
    - Do not invent measurements or facts.
    - Mention that this analysis is based on a sample video.
    - Video timestamps represent seconds into the video,
      not actual clock time.
    - Explain that congestion observations are estimates.
    - Use professional language and clear bullet points.
    """

    api_key = get_api_key()

    if not api_key:
        st.error("Gemini API key not found in secrets.toml.")
        return None

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt
        )

        report = response.text

        if not report:
            st.error("Gemini returned an empty report.")
            return None

        OUTPUT_DIR.mkdir(exist_ok=True)

        with open(REPORT_FILE, "w", encoding="utf-8") as file:
            file.write(report)

        return report

    except Exception as error:
        st.error(f"AI report generation failed: {error}")
        return None


# --------------------------------------------------
# PAGE DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #F4F6F8;
    color: #111111;
}

h1, h2, h3 {
    color: #111111;
}

.report-box {
    background-color: white;
    padding: 25px;
    border-radius: 12px;
    border: 1px solid #DADDE1;
    color: #111111;
}

.stButton > button {
    background-color: #111111;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
}

.stButton > button:hover {
    background-color: #333333;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PAGE CONTENT
# --------------------------------------------------

st.title("AI Traffic Analysis Report")

st.write(
    "Generate an intelligent traffic report using "
    "the results from your vehicle detection system."
)

st.divider()

if st.button("Generate AI Traffic Report", use_container_width=True):

    with st.spinner("Generating your traffic report..."):
        report = generate_report()

    if report:
        st.session_state["traffic_report"] = report

if "traffic_report" in st.session_state:

    st.subheader("Generated Traffic Report")

    st.markdown(
        f'<div class="report-box">{st.session_state["traffic_report"]}</div>',
        unsafe_allow_html=True
    )

    st.download_button(
        label="Download AI Report",
        data=st.session_state["traffic_report"],
        file_name="AI_Traffic_Report.txt",
        mime="text/plain",
        use_container_width=True
    )

elif REPORT_FILE.exists():

    with open(REPORT_FILE, "r", encoding="utf-8") as file:
        saved_report = file.read()

    st.subheader("Previously Generated Report")
    st.markdown(saved_report)

    st.download_button(
        "Download AI Report",
        data=saved_report,
        file_name="AI_Traffic_Report.txt",
        mime="text/plain",
        use_container_width=True
    )
