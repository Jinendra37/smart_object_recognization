from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

# Project settings
CAMERA_INDEX = 0
MODEL_NAME = "yolov8n.pt"
CONFIDENCE = 0.35

SAVE_FOLDER = Path(__file__).resolve().parent / "captured_photos"
SAVE_FOLDER.mkdir(exist_ok=True)


def main():
    print("Loading AI model...")

    try:
        model = YOLO(MODEL_NAME)
    except Exception as error:
        print("Model loading failed:", error)
        return

    # Open laptop webcam
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("Camera not found. Check webcam permissions.")
        return

    print("Camera started!")
    print("Press C to capture photo")
    print("Press Q to quit")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Unable to read camera frame.")
                break

            # Detect objects
            results = model.predict(
                frame,
                conf=CONFIDENCE,
                imgsz=640,
                verbose=False
            )

            # Draw object labels and boxes
            output = results[0].plot()

            count = len(results[0].boxes)
            cv2.putText(
                output,
                f"Objects detected: {count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.imshow("Smart Object Recognition", output)

            key = cv2.waitKey(1) & 0xFF

            # Capture photo
            if key == ord('c'):
                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )

                original = SAVE_FOLDER / f"{timestamp}_original.jpg"
                detected = SAVE_FOLDER / f"{timestamp}_detected.jpg"

                cv2.imwrite(str(original), frame)
                cv2.imwrite(str(detected), output)

                print("Photo saved successfully!")
                print("Original:", original)
                print("Detected:", detected)

            # Close camera
            elif key == ord('q') or key == 27:
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camera closed.")


if __name__ == "__main__":
    main()