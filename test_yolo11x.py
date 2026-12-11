from ultralytics import YOLO

# Load YOLO11x model
model = YOLO("yolo11x.pt")

# Test vehicle detection
results = model.predict(
    source="data/videos/Test_Video.mp4",
    save=True,
    conf=0.25
)

print("YOLO11x is working successfully!")