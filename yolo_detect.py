from ultralytics import YOLO
import argparse

# Load trained model
model = YOLO("my_model.pt")   # ✔ correct file name

def run_detection(source):
    results = model.predict(
        source=source,   # 0 = webcam, or image/video path
        show=True,
        save=True
    )
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0",
                        help="0 for webcam, image path, or video path")
    args = parser.parse_args()

    run_detection(args.source)