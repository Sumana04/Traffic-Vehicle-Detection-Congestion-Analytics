import cv2
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

# ---------------------------------------
# PROJECT PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "yolo11n.pt"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------
# VEHICLE CLASSES
# ---------------------------------------

VEHICLE_CLASSES = {
    2: "Car",
    3: "Bike",
    5: "Bus",
    7: "Truck"
}


# ---------------------------------------
# MAIN TRACKING FUNCTION
# ---------------------------------------

def track_vehicles(video_path, progress_callback=None):

    video_path = Path(video_path)

    OUTPUT_VIDEO = OUTPUT_DIR / "vehicle_counting.mp4"
    OUTPUT_CSV = OUTPUT_DIR / "vehicle_counts.csv"
    EVENTS_CSV = OUTPUT_DIR / "vehicle_events.csv"

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    print("Loading YOLO model...")

    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Cannot open uploaded video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0:
        fps = 25

    line_y = int(height * 0.70)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (width, height)
    )

    if not out.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video.")

    # -----------------------------------
    # VEHICLE COUNTERS
    # -----------------------------------

    vehicle_counts = {
        "Car": 0,
        "Bike": 0,
        "Bus": 0,
        "Truck": 0
    }

    direction_counts = {
        "UP": 0,
        "DOWN": 0
    }

    total_count = 0

    frame_number = 0

    vehicle_events = []

    previous_positions = {}

    counted_ids = set()

    print("Starting vehicle tracking...")

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_number += 1

            video_time = frame_number / fps

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.15,
                iou=0.50,
                classes=[2, 3, 5, 7],
                verbose=False
            )

            # -----------------------------------
            # PROCESS VEHICLES
            # -----------------------------------

            for result in results:

                if result.boxes is None:
                    continue

                if result.boxes.id is None:
                    continue

                boxes = result.boxes.xyxy.cpu().numpy()

                class_ids = result.boxes.cls.cpu().numpy()

                track_ids = (
                    result.boxes.id.cpu()
                    .numpy()
                    .astype(int)
                )

                for box, class_id, track_id in zip(
                    boxes,
                    class_ids,
                    track_ids
                ):

                    class_id = int(class_id)
                    track_id = int(track_id)

                    if class_id not in VEHICLE_CLASSES:
                        continue

                    vehicle_name = VEHICLE_CLASSES[class_id]

                    x1, y1, x2, y2 = map(int, box)

                    center_x = (x1 + x2) // 2

                    center_y = y2

                    # --------------------------------
                    # COUNT VEHICLE ONLY ONCE
                    # --------------------------------

                    if track_id in previous_positions:

                        previous_y = previous_positions[track_id]

                        direction = None

                        if (
                            previous_y < line_y
                            and center_y >= line_y
                        ):
                            direction = "DOWN"

                        elif (
                            previous_y > line_y
                            and center_y <= line_y
                        ):
                            direction = "UP"

                        if (
                            direction is not None
                            and track_id not in counted_ids
                        ):

                            vehicle_counts[vehicle_name] += 1

                            direction_counts[direction] += 1

                            total_count += 1

                            counted_ids.add(track_id)

                            vehicle_events.append({
                                "Vehicle ID": track_id,
                                "Vehicle Type": vehicle_name,
                                "Direction": direction,
                                "Video Time (seconds)": round(
                                    video_time, 2
                                )
                            })

                    previous_positions[track_id] = center_y

                    # --------------------------------
                    # DRAW DETECTION BOX
                    # --------------------------------

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    label = f"{vehicle_name} ID:{track_id}"

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2
                    )

                    cv2.circle(
                        frame,
                        (center_x, center_y),
                        5,
                        (255, 0, 0),
                        -1
                    )

            # -----------------------------------
            # DRAW COUNTING LINE
            # -----------------------------------

            cv2.line(
                frame,
                (0, line_y),
                (width, line_y),
                (0, 0, 255),
                3
            )

            cv2.putText(
                frame,
                "COUNTING LINE",
                (20, line_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            # -----------------------------------
            # DASHBOARD OVERLAY
            # -----------------------------------

            overlay = frame.copy()

            cv2.rectangle(
                overlay,
                (10, 10),
                (260, 300),
                (0, 0, 0),
                -1
            )

            cv2.addWeighted(
                overlay,
                0.65,
                frame,
                0.35,
                0,
                frame
            )

            dashboard = [
                f"TOTAL: {total_count}",
                f"Cars: {vehicle_counts['Car']}",
                f"Bikes: {vehicle_counts['Bike']}",
                f"Buses: {vehicle_counts['Bus']}",
                f"Trucks: {vehicle_counts['Truck']}",
                f"UP: {direction_counts['UP']}",
                f"DOWN: {direction_counts['DOWN']}"
            ]

            y_position = 45

            for text in dashboard:

                cv2.putText(
                    frame,
                    text,
                    (25, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2
                )

                y_position += 35

            out.write(frame)

            # -----------------------------------
            # UPDATE STREAMLIT PROGRESS
            # -----------------------------------

            if (
                progress_callback is not None
                and total_frames > 0
            ):

                progress = min(
                    frame_number / total_frames,
                    1.0
                )

                progress_callback(progress)

    finally:

        cap.release()
        out.release()

    # ---------------------------------------
    # SAVE VEHICLE COUNT CSV
    # ---------------------------------------

    count_data = {
        "Vehicle Type": [
            "Car",
            "Bike",
            "Bus",
            "Truck"
        ],

        "Count": [
            vehicle_counts["Car"],
            vehicle_counts["Bike"],
            vehicle_counts["Bus"],
            vehicle_counts["Truck"]
        ]
    }

    pd.DataFrame(count_data).to_csv(
        OUTPUT_CSV,
        index=False
    )

    # ---------------------------------------
    # SAVE EVENT CSV
    # ---------------------------------------

    events_df = pd.DataFrame(
        vehicle_events,
        columns=[
            "Vehicle ID",
            "Vehicle Type",
            "Direction",
            "Video Time (seconds)"
        ]
    )

    events_df.to_csv(
        EVENTS_CSV,
        index=False
    )

    # ---------------------------------------
    # RETURN RESULTS
    # ---------------------------------------

    return {
        "total": total_count,
        "vehicle_counts": vehicle_counts,
        "direction_counts": direction_counts,
        "output_video": str(OUTPUT_VIDEO),
        "counts_csv": str(OUTPUT_CSV),
        "events_csv": str(EVENTS_CSV)
    }


# ---------------------------------------
# RUN DIRECTLY FOR TESTING
# ---------------------------------------

if __name__ == "__main__":

    VIDEO_PATH = BASE_DIR / "data" / "videos" / "Test Video.mp4"

    results = track_vehicles(VIDEO_PATH)

    print("\n========== FINAL VEHICLE REPORT ==========")

    print("Total Vehicles:", results["total"])

    for vehicle, count in results["vehicle_counts"].items():
        print(f"{vehicle}: {count}")

    print("UP Direction:", results["direction_counts"]["UP"])
    print("DOWN Direction:", results["direction_counts"]["DOWN"])

    print("\nVehicle counting completed!")
