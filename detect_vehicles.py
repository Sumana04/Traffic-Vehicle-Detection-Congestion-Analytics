import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open your traffic video
video = cv2.VideoCapture("data/videos/Test Video.mp4")

if not video.isOpened():
    print("Error: Cannot open video!")
    exit()

print("Vehicle detection started!")

# Vehicle class IDs
vehicle_classes = [2, 3, 5, 7]

while True:
    ret, frame = video.read()

    if not ret:
        break

    # Detect vehicles
    results = model(frame, conf=0.35, verbose=False)

    for result in results:
        for box in result.boxes:

            cls = int(box.cls[0])

            if cls in vehicle_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                name = model.names[cls]

                # Draw green rectangle
                cv2.rectangle(
                    frame, (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )

                # Display vehicle name
                cv2.putText(
                    frame, name, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2
                )

    cv2.imshow("Traffic Vehicle Detection", frame)

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()

print("Vehicle detection completed!")
