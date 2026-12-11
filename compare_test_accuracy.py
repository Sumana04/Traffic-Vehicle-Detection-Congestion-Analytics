
import pandas as pd
from pathlib import Path
import re

# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

AUTO_FILE = OUTPUT_DIR / "test_run_results.csv"
MANUAL_FILE = OUTPUT_DIR / "test_manual_counts.csv"

RESULT_FILE = OUTPUT_DIR / "five_video_accuracy.csv"

VEHICLES = ["Car", "Motorcycle", "Bus", "Truck"]

# -----------------------------------------
# 2. CHECK FILES
# -----------------------------------------

if not AUTO_FILE.exists():
    raise FileNotFoundError(f"File not found: {AUTO_FILE}")

if not MANUAL_FILE.exists():
    raise FileNotFoundError(f"File not found: {MANUAL_FILE}")

auto_df = pd.read_csv(AUTO_FILE)
manual_df = pd.read_csv(MANUAL_FILE)

# Clean column headers
auto_df.columns = auto_df.columns.str.strip()
manual_df.columns = manual_df.columns.str.strip()

required_columns = ["Video Name"] + VEHICLES

for column in required_columns:
    if column not in auto_df.columns:
        raise ValueError(f"Missing automatic column: {column}")

    if column not in manual_df.columns:
        raise ValueError(f"Missing manual column: {column}")

# -----------------------------------------
# 3. NORMALIZE VIDEO FILENAMES
# -----------------------------------------

def normalize_filename(filename):
    filename = str(filename).strip()
    filename = Path(filename).stem
    filename = filename.casefold()
    filename = re.sub(r"[^a-z0-9]", "", filename)
    return filename

auto_df["Match Key"] = auto_df["Video Name"].apply(
    normalize_filename
)

manual_df["Match Key"] = manual_df["Video Name"].apply(
    normalize_filename
)

print("\nAUTOMATIC VIDEO FILENAMES:")
print(auto_df["Video Name"].to_string(index=False))

print("\nMANUAL VIDEO FILENAMES:")
print(manual_df["Video Name"].to_string(index=False))

# Check duplicate matching keys
if auto_df["Match Key"].duplicated().any():
    raise ValueError("Duplicate automatic video filenames after normalization.")

if manual_df["Match Key"].duplicated().any():
    raise ValueError("Duplicate manual video filenames after normalization.")

# -----------------------------------------
# 4. CONVERT COUNTS TO NUMBERS
# -----------------------------------------

for vehicle in VEHICLES:
    auto_df[vehicle] = pd.to_numeric(
        auto_df[vehicle], errors="coerce"
    ).fillna(0)

    manual_df[vehicle] = pd.to_numeric(
        manual_df[vehicle], errors="coerce"
    ).fillna(0)

# -----------------------------------------
# 5. MATCH BOTH CSV FILES
# -----------------------------------------

merged = pd.merge(
    auto_df,
    manual_df,
    on="Match Key",
    how="outer",
    suffixes=("_YOLO", "_Manual"),
    indicator=True
)

unmatched = merged[merged["_merge"] != "both"]

if not unmatched.empty:
    print("\nUNMATCHED VIDEO FILENAMES:")
    print(unmatched[
        ["Video Name_YOLO", "Video Name_Manual", "_merge"]
    ].to_string(index=False))

    raise ValueError(
        "Some video filenames could not be matched. "
        "Check the filenames displayed above."
    )

print("\nMatched videos:", len(merged))

# -----------------------------------------
# 6. CALCULATE ACCURACY
# -----------------------------------------

results = []

for _, row in merged.iterrows():

    manual_total = 0
    auto_total = 0
    total_difference = 0

    result = {
        "Video Name": row["Video Name_YOLO"]
    }

    for vehicle in VEHICLES:

        manual = int(row[f"{vehicle}_Manual"])
        automatic = int(row[f"{vehicle}_YOLO"])

        difference = abs(manual - automatic)

        manual_total += manual
        auto_total += automatic
        total_difference += difference

        if manual > 0:
            accuracy = max(
                0,
                (1 - difference / manual) * 100
            )
            accuracy = round(accuracy, 2)
        else:
            accuracy = "N/A" if automatic > 0 else 100.0

        result[f"{vehicle} Manual"] = manual
        result[f"{vehicle} YOLO"] = automatic
        result[f"{vehicle} Difference"] = difference
        result[f"{vehicle} Accuracy (%)"] = accuracy

    if manual_total > 0:
        overall = max(
            0,
            (1 - total_difference / manual_total) * 100
        )
        overall = round(overall, 2)
    else:
        overall = "N/A" if auto_total > 0 else 100.0

    result["Manual Total"] = manual_total
    result["YOLO Total"] = auto_total
    result["Overall Accuracy (%)"] = overall

    results.append(result)

# -----------------------------------------
# 7. SAVE RESULTS
# -----------------------------------------

result_df = pd.DataFrame(results)

result_df.to_csv(RESULT_FILE, index=False)

# -----------------------------------------
# 8. DISPLAY RESULTS
# -----------------------------------------

print("\n" + "=" * 70)
print("FIVE VIDEO ACCURACY ANALYSIS")
print("=" * 70)

print(result_df.to_string(index=False))

# -----------------------------------------
# 9. OVERALL FIVE VIDEO ACCURACY
# -----------------------------------------

total_manual = 0
total_difference = 0

for _, row in result_df.iterrows():
    total_manual += int(row["Manual Total"])

    for vehicle in VEHICLES:
        total_difference += int(row[f"{vehicle} Difference"])

if total_manual > 0:
    overall_accuracy = max(
        0,
        (1 - total_difference / total_manual) * 100
    )

    print("\nOVERALL FIVE-VIDEO COUNT AGREEMENT")
    print(f"{overall_accuracy:.2f}%")
else:
    print("\nAccuracy unavailable: manual counts are zero.")

print("\nResults saved successfully:")
print(RESULT_FILE)
