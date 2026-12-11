import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

MANUAL_FILE = OUTPUT_DIR / "manual_counts.csv"
AUTO_FILE = OUTPUT_DIR / "vehicle_counts.csv"


def calculate_accuracy():

    if not MANUAL_FILE.exists():
        raise FileNotFoundError("manual_counts.csv not found.")

    if not AUTO_FILE.exists():
        raise FileNotFoundError("vehicle_counts.csv not found.")

    manual_df = pd.read_csv(MANUAL_FILE)
    auto_df = pd.read_csv(AUTO_FILE)

    vehicle_types = ["Car", "Motorcycle", "Bus", "Truck"]

    # Read manual counts
    manual_counts = {}

    for vehicle in vehicle_types:
        row = manual_df[
            manual_df["Vehicle Type"].astype(str).str.strip().str.lower()
            == vehicle.lower()
        ]

        manual_counts[vehicle] = (
            int(pd.to_numeric(row["Manual Count"], errors="coerce").fillna(0).sum())
            if not row.empty else 0
        )

    # Read automatic counts
    auto_counts = {vehicle: 0 for vehicle in vehicle_types}

    if {"Vehicle Type", "Count"}.issubset(auto_df.columns):

        for vehicle in vehicle_types:
            row = auto_df[
                auto_df["Vehicle Type"].astype(str).str.strip().str.lower()
                == vehicle.lower()
            ]

            auto_counts[vehicle] = int(
                pd.to_numeric(row["Count"], errors="coerce").fillna(0).sum()
            )

    else:
        for vehicle in vehicle_types:
            if vehicle in auto_df.columns:
                value = pd.to_numeric(
                    auto_df[vehicle].iloc[0], errors="coerce"
                )
                auto_counts[vehicle] = int(value) if pd.notna(value) else 0

    # Calculate accuracy
    results = []

    for vehicle in vehicle_types:

        manual = manual_counts[vehicle]
        automatic = auto_counts[vehicle]

        difference = abs(manual - automatic)

        if manual > 0:
            accuracy = max(0, (1 - difference / manual) * 100)
        elif automatic == 0:
            accuracy = 100.0
        else:
            accuracy = 0.0

        results.append({
            "Vehicle Type": vehicle,
            "Manual Count": manual,
            "YOLO Count": automatic,
            "Difference": difference,
            "Accuracy (%)": round(accuracy, 2)
        })

    result_df = pd.DataFrame(results)

    manual_total = sum(manual_counts.values())
    auto_total = sum(auto_counts.values())
    total_difference = abs(manual_total - auto_total)

    if manual_total > 0:
        overall_accuracy = max(
            0, (1 - total_difference / manual_total) * 100
        )
    elif auto_total == 0:
        overall_accuracy = 100.0
    else:
        overall_accuracy = 0.0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(
        OUTPUT_DIR / "accuracy_results.csv",
        index=False
    )

    return result_df, round(overall_accuracy, 2), manual_total, auto_total
