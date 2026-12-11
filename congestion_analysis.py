
import pandas as pd
from pathlib import Path

# ---------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

EVENTS_FILE = BASE_DIR / "outputs" / "vehicle_events.csv"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

VOLUME_FILE = OUTPUT_DIR / "traffic_volume.csv"
SUMMARY_FILE = OUTPUT_DIR / "congestion_summary.csv"

# ---------------------------------------
# 2. LOAD VEHICLE EVENT DATA
# ---------------------------------------

def analyze_congestion():

    print("Loading vehicle event records...")

    if not EVENTS_FILE.exists():
        print("ERROR: vehicle_events.csv not found!")
        return

    df = pd.read_csv(EVENTS_FILE)

    if df.empty:
        print("No vehicle crossing records available.")
        return

    required_columns = [
        "Vehicle Type",
        "Direction",
        "Video Time (seconds)"
    ]

    if not all(column in df.columns for column in required_columns):
        print("ERROR: Required columns are missing.")
        return

    # -----------------------------------
    # 3. CREATE TIME INTERVALS
    # -----------------------------------

    interval_seconds = 10

    df["Time Interval"] = (
        df["Video Time (seconds)"] // interval_seconds
    ) * interval_seconds

    # -----------------------------------
    # 4. CALCULATE TRAFFIC VOLUME
    # -----------------------------------

    traffic_volume = (
        df.groupby("Time Interval")
        .size()
        .reset_index(name="Vehicle Count")
    )

    traffic_volume["Time Interval"] = (
        traffic_volume["Time Interval"].astype(int)
    )

    # -----------------------------------
    # 5. CLASSIFY CONGESTION
    # -----------------------------------

    def get_congestion_level(count):

        # Example thresholds for demonstration.
        if count <= 5:
            return "Low"

        elif count <= 15:
            return "Moderate"

        else:
            return "High"

    traffic_volume["Congestion Level"] = (
        traffic_volume["Vehicle Count"]
        .apply(get_congestion_level)
    )

    # -----------------------------------
    # 6. VEHICLE TYPE ANALYSIS
    # -----------------------------------

    vehicle_type_analysis = (
        df.groupby("Vehicle Type")
        .size()
        .reset_index(name="Total Count")
    )

    # -----------------------------------
    # 7. DIRECTION ANALYSIS
    # -----------------------------------

    direction_analysis = (
        df.groupby("Direction")
        .size()
        .reset_index(name="Total Vehicles")
    )

    # -----------------------------------
    # 8. FIND PEAK TRAFFIC INTERVAL
    # -----------------------------------

    peak_interval = traffic_volume.loc[
        traffic_volume["Vehicle Count"].idxmax()
    ]

    peak_time = int(peak_interval["Time Interval"])
    peak_count = int(peak_interval["Vehicle Count"])
    peak_level = peak_interval["Congestion Level"]

    # -----------------------------------
    # 9. SAVE REPORTS
    # -----------------------------------

    traffic_volume.to_csv(VOLUME_FILE, index=False)

    vehicle_type_analysis.to_csv(
        OUTPUT_DIR / "vehicle_type_analysis.csv",
        index=False
    )

    direction_analysis.to_csv(
        OUTPUT_DIR / "direction_analysis.csv",
        index=False
    )

    summary = pd.DataFrame({
        "Metric": [
            "Total Vehicles",
            "Peak Traffic Interval (seconds)",
            "Peak Interval Vehicle Count",
            "Peak Congestion Level"
        ],
        "Value": [
            len(df),
            peak_time,
            peak_count,
            peak_level
        ]
    })

    summary.to_csv(SUMMARY_FILE, index=False)

    # -----------------------------------
    # 10. DISPLAY RESULTS
    # -----------------------------------

    print("\n========== CONGESTION ANALYSIS ==========")

    print("\nTraffic Volume:")
    print(traffic_volume.to_string(index=False))

    print("\nVehicle Type Analysis:")
    print(vehicle_type_analysis.to_string(index=False))

    print("\nDirection Analysis:")
    print(direction_analysis.to_string(index=False))

    print("\nPeak Traffic Interval:", peak_time, "seconds")
    print("Vehicles in Peak Interval:", peak_count)
    print("Congestion Level:", peak_level)

    print("\nReports saved successfully!")


# ---------------------------------------
# 11. RUN ANALYSIS
# ---------------------------------------

if __name__ == "__main__":
    analyze_congestion()
