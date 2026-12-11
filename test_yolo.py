
import cv2
from ultralytics import YOLO
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "yolo11n.pt"
VIDEO_PATH = BASE_DIR / "data" / "videos" / "Test Video.mp4"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load YOLO model
model = YOLO(str(MODEL_PATH))

# Open video
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise Exception("Unable to open video!")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

output_path = OUTPUT_DIR / "vehicle_detection.mp4"

writer = cv2.VideoWriter(
    str(output_path),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps if fps > 0 else 25,
    (width, height)
)

# COCO vehicle classes
vehicle_classes = [2, 3, 5, 7]

print("Starting vehicle detection...")

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # Detect vehicles
    results = model(
        frame,
        conf=0.25,
        classes=vehicle_classes,
        verbose=False
    )

    # Draw boxes and labels
    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            vehicle_name = model.names[class_id]

            label = f"{vehicle_name} {confidence:.2f}"

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw label background
            cv2.rectangle(
                frame,
                (x1, max(0, y1 - 25)),
                (x1 + 170, y1),
                (0, 255, 0),
                -1
            )

            # Draw vehicle name
            cv2.putText(
                frame,
                label,
                (x1 + 3, max(18, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )

    # Display video
    cv2.imshow("Vehicle Detection", frame)

    # Save processed video
    writer.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print("Vehicle detection completed!")
print("Saved video:", output_path)
