
import pandas as pd
from pathlib import Path

# ---------------------------------------
# PROJECT PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

EVENTS_FILE = OUTPUT_DIR / "vehicle_events.csv"

OUTPUT_DIR.mkdir(exist_ok=True)


def analyze_congestion():

    print("Starting Traffic Analysis...")

    if not EVENTS_FILE.exists():
        print("ERROR: vehicle_events.csv not found!")
        return

    df = pd.read_csv(EVENTS_FILE)

    if df.empty:
        print("No vehicle crossing records available.")
        return

    # -----------------------------------
    # CHECK AND CLEAN DATA
    # -----------------------------------

    required = [
        "Vehicle Type",
        "Direction",
        "Video Time (seconds)"
    ]

    if not all(col in df.columns for col in required):
        print("Required columns are missing.")
        return

    df["Video Time (seconds)"] = pd.to_numeric(
        df["Video Time (seconds)"],
        errors="coerce"
    )

    df = df.dropna(subset=["Video Time (seconds)"])

    if df.empty:
        print("No valid vehicle timestamps available.")
        return

    # -----------------------------------
    # TRAFFIC VOLUME
    # -----------------------------------

    df["Time Interval"] = (
        df["Video Time (seconds)"] // 10
    ) * 10

    traffic_volume = (
        df.groupby("Time Interval")
        .size()
        .reset_index(name="Vehicle Count")
    )

    traffic_volume["Time Interval"] = (
        traffic_volume["Time Interval"].astype(int)
    )

    # -----------------------------------
    # CONGESTION CLASSIFICATION
    # -----------------------------------

    def congestion_level(count):

        if count <= 5:
            return "Low"

        elif count <= 15:
            return "Moderate"

        else:
            return "High"

    traffic_volume["Congestion Level"] = (
        traffic_volume["Vehicle Count"]
        .apply(congestion_level)
    )

    traffic_volume.to_csv(
        OUTPUT_DIR / "traffic_volume.csv",
        index=False
    )

    # -----------------------------------
    # VEHICLE TYPE ANALYSIS
    # -----------------------------------

    vehicle_type = (
        df.groupby("Vehicle Type")
        .size()
        .reset_index(name="Total Count")
    )

    vehicle_type.to_csv(
        OUTPUT_DIR / "vehicle_type_analysis.csv",
        index=False
    )

    # -----------------------------------
    # VEHICLE DIRECTION ANALYSIS
    # -----------------------------------

    direction = (
        df.groupby("Direction")
        .size()
        .reset_index(name="Total Vehicles")
    )

    direction.to_csv(
        OUTPUT_DIR / "direction_analysis.csv",
        index=False
    )

    # -----------------------------------
    # PEAK TRAFFIC INFORMATION
    # -----------------------------------

    peak = traffic_volume.loc[
        traffic_volume["Vehicle Count"].idxmax()
    ]

    peak_time = int(peak["Time Interval"])
    peak_count = int(peak["Vehicle Count"])
    peak_level = peak["Congestion Level"]

    total_vehicles = len(df)

    # -----------------------------------
    # CREATE PEAK SUMMARY
    # -----------------------------------

    summary = pd.DataFrame({
        "Metric": [
            "Total Vehicles",
            "Peak Traffic Interval",
            "Peak Interval Vehicle Count",
            "Peak Congestion Level",
            "Total Time Intervals"
        ],

        "Value": [
            total_vehicles,
            f"{peak_time} - {peak_time + 10} seconds",
            peak_count,
            peak_level,
            len(traffic_volume)
        ]
    })

    summary.to_csv(
        OUTPUT_DIR / "congestion_summary.csv",
        index=False
    )

    # -----------------------------------
    # SAVE DIRECTION AND TYPE DATA
    # -----------------------------------

    print("\n========== TRAFFIC ANALYSIS ==========")

    print("\nTraffic Volume:")
    print(traffic_volume.to_string(index=False))

    print("\nVehicle Type Analysis:")
    print(vehicle_type.to_string(index=False))

    print("\nDirection Analysis:")
    print(direction.to_string(index=False))

    print("\nPEAK TRAFFIC INFORMATION")
    print("Total Vehicles:", total_vehicles)
    print("Peak Interval:", peak_time, "-", peak_time + 10, "seconds")
    print("Peak Vehicle Count:", peak_count)
    print("Congestion Level:", peak_level)

    print("\nAll analysis files saved successfully!")


if __name__ == "__main__":
    analyze_congestion()
