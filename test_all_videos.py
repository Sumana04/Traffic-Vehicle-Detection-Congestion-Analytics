import pandas as pd
from pathlib import Path
from track_vehicles import track_vehicles

# ---------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent

VIDEO_DIR = BASE_DIR / "data" / "videos"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

RESULT_FILE = OUTPUT_DIR / "test_run_results.csv"

# Supported video formats
VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]

# ---------------------------------------
# 2. FIND ALL FIVE VIDEOS
# ---------------------------------------

video_files = sorted([
    file for file in VIDEO_DIR.iterdir()
    if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS
])

if not video_files:
    print("No videos found in:", VIDEO_DIR)
    print("Please place your five videos inside data/videos.")
    raise SystemExit

print("\nTotal videos found:", len(video_files))

# ---------------------------------------
# 3. PROCESS EACH VIDEO
# ---------------------------------------

all_results = []

for index, video_path in enumerate(video_files, start=1):

    print("\n-----------------------------------")
    print(f"Processing video {index}/{len(video_files)}")
    print("Video:", video_path.name)
    print("-----------------------------------")

    try:
        # Remove previous output CSVs
        count_file = OUTPUT_DIR / "vehicle_counts.csv"
        event_file = OUTPUT_DIR / "vehicle_events.csv"

        if count_file.exists():
            count_file.unlink()

        if event_file.exists():
            event_file.unlink()

        # Run vehicle detection and tracking
        track_vehicles(str(video_path))

        # Read generated results
        car = 0
        motorcycle = 0
        bus = 0
        truck = 0

        if count_file.exists():
            df = pd.read_csv(count_file)

            if not df.empty:
                if "Vehicle Type" in df.columns and "Count" in df.columns:
                    counts = df.groupby("Vehicle Type")["Count"].sum()
                    car = int(counts.get("Car", 0))
                    motorcycle = int(counts.get("Motorcycle", 0))
                    bus = int(counts.get("Bus", 0))
                    truck = int(counts.get("Truck", 0))

                else:
                    row = df.iloc[0]
                    car = int(row.get("Car", 0))
                    motorcycle = int(row.get("Motorcycle", 0))
                    bus = int(row.get("Bus", 0))
                    truck = int(row.get("Truck", 0))

        elif event_file.exists():
            events = pd.read_csv(event_file)

            if "Vehicle Type" in events.columns:
                counts = events["Vehicle Type"].value_counts()
                car = int(counts.get("Car", 0))
                motorcycle = int(counts.get("Motorcycle", 0))
                bus = int(counts.get("Bus", 0))
                truck = int(counts.get("Truck", 0))

        total = car + motorcycle + bus + truck

        all_results.append({
            "Video Name": video_path.name,
            "Car": car,
            "Motorcycle": motorcycle,
            "Bus": bus,
            "Truck": truck,
            "Total Vehicles": total,
            "Status": "Success"
        })

        print("Car:", car)
        print("Motorcycle:", motorcycle)
        print("Bus:", bus)
        print("Truck:", truck)
        print("Total vehicles:", total)

    except Exception as error:
        print("Error processing:", video_path.name)
        print(error)

        all_results.append({
            "Video Name": video_path.name,
            "Car": 0,
            "Motorcycle": 0,
            "Bus": 0,
            "Truck": 0,
            "Total Vehicles": 0,
            "Status": "Failed"
        })

# ---------------------------------------
# 4. SAVE ALL VIDEO RESULTS
# ---------------------------------------

results_df = pd.DataFrame(all_results)
results_df.to_csv(RESULT_FILE, index=False)

print("\n===================================")
print("ALL VIDEO TESTING COMPLETED")
print("===================================")

print(results_df.to_string(index=False))

print("\nResults saved to:", RESULT_FILE)
