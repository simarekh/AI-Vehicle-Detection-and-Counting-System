from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "runs/detect/models/vehicle_detector-4/weights/best.pt"
VIDEO_PATH = PROJECT_ROOT / "data/raw_videos/traffic_video.mp4"


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    model = YOLO(str(MODEL_PATH))
    model.predict(
        source=str(VIDEO_PATH),
        imgsz=416,
        conf=0.25,
        save=True,
        project=str(PROJECT_ROOT / "runs/final"),
        name="vehicle_detection",
        exist_ok=True,
    )
    print("Vehicle detection completed!")
    print(PROJECT_ROOT / "runs/final/vehicle_detection")


if __name__ == "__main__":
    main()
