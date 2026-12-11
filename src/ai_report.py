
import pandas as pd
from pathlib import Path
from google import genai
import streamlit as st

# ---------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

COUNTS_FILE = OUTPUT_DIR / "vehicle_counts.csv"
EVENTS_FILE = OUTPUT_DIR / "vehicle_events.csv"

# ---------------------------------------
# 2. LOAD GEMINI API KEY
# ---------------------------------------

def get_api_key():

    secrets_file = BASE_DIR / ".streamlit" / "secrets.toml"

    if not secrets_file.exists():
        raise FileNotFoundError(
            "Gemini API key file not found."
        )

    return st.secrets["GEMINI_API_KEY"]


# ---------------------------------------
# 3. GENERATE TRAFFIC REPORT
# ---------------------------------------

def generate_traffic_report():

    if not COUNTS_FILE.exists() or not EVENTS_FILE.exists():
        return "Vehicle analysis files are missing. Run vehicle tracking first."

    counts_df = pd.read_csv(COUNTS_FILE)
    events_df = pd.read_csv(EVENTS_FILE)

    if events_df.empty:
        return "No vehicle crossing records are available for AI analysis."

    total_vehicles = int(counts_df["Count"].sum())

    vehicle_summary = counts_df.to_string(index=False)

    # -----------------------------------
    # PEAK TRAFFIC CALCULATION
    # -----------------------------------

    events_df["Video Time (seconds)"] = pd.to_numeric(
        events_df["Video Time (seconds)"],
        errors="coerce"
    )

    events_df = events_df.dropna(
        subset=["Video Time (seconds)"]
    )

    events_df["Time Interval"] = (
        events_df["Video Time (seconds)"] // 10
    ) * 10

    traffic_volume = (
        events_df.groupby("Time Interval")
        .size()
        .reset_index(name="Vehicle Count")
    )

    peak = traffic_volume.loc[
        traffic_volume["Vehicle Count"].idxmax()
    ]

    peak_time = int(peak["Time Interval"])
    peak_count = int(peak["Vehicle Count"])

    # -----------------------------------
    # DIRECTION ANALYSIS
    # -----------------------------------

    direction_summary = (
        events_df.groupby("Direction")
        .size()
        .to_dict()
    )

    # -----------------------------------
    # VEHICLE TYPE ANALYSIS
    # -----------------------------------

    vehicle_type = (
        events_df.groupby("Vehicle Type")
        .size()
        .to_dict()
    )

    # -----------------------------------
    # CREATE AI PROMPT
    # -----------------------------------

    prompt = f"""
    You are a professional traffic analytics assistant.

    Analyse the following traffic video data.

    Total Vehicles: {total_vehicles}

    Vehicle Counts:
    {vehicle_summary}

    Vehicle Type Distribution:
    {vehicle_type}

    Direction Analysis:
    {direction_summary}

    Peak Traffic Interval:
    {peak_time} to {peak_time + 10} seconds

    Vehicles During Peak Interval:
    {peak_count}

    Generate a professional traffic analysis report with:

    1. Traffic Overview
    2. Vehicle Distribution
    3. Peak Traffic Analysis
    4. Direction Analysis
    5. Traffic Observations
    6. Recommendations for Traffic Police

    Use clear headings and bullet points.

    Do not invent traffic measurements or facts.
    Mention that the data comes from a video sample.
    """

    # -----------------------------------
    # CALL GEMINI API
    # -----------------------------------

    try:

        client = genai.Client(
            api_key=get_api_key()
        )

        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt
        )

        report = response.text

        # Save AI report
        report_file = OUTPUT_DIR / "ai_traffic_report.txt"

        with open(report_file, "w", encoding="utf-8") as file:
            file.write(report)

        return report

    except Exception as e:

        return f"AI report generation failed: {str(e)}"


if __name__ == "__main__":

    report = generate_traffic_report()

    print("\n========== AI TRAFFIC REPORT ==========\n")
    print(report)
