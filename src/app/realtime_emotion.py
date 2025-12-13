import argparse
import os

import cv2
import numpy as np
import tensorflow as tf
import yaml

# Read config.yaml
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "src", "config", "config.yaml")

with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)

IMG_SIZE = cfg["data"]["img_size"]
BEST_MODEL_PATH = os.path.join(BASE_DIR, cfg["model"]["best_model_path"])

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def build_arg_parser():
    p = argparse.ArgumentParser(description="Realtime emotion detection demo (CNN)")
    p.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    return p


def preprocess_face_gray(face_gray, img_size):
    face_resized = cv2.resize(face_gray, (img_size, img_size))
    face_resized = face_resized.astype("float32") / 255.0
    face_resized = np.expand_dims(face_resized, axis=-1)  # (H,W,1)
    face_resized = np.expand_dims(face_resized, axis=0)   # (1,H,W,1)
    return face_resized


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    print(f"Loading CNN model from: {BEST_MODEL_PATH}")
    model = tf.keras.models.load_model(BEST_MODEL_PATH)

    print(f"Using camera index {args.camera}")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open webcam (camera index {args.camera}).")
        return

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if hasattr(face_cascade, "empty") and face_cascade.empty():
        print(f"Failed to load Haar cascade at '{cascade_path}'")
        cap.release()
        return

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Failed to grab frame")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        for (x, y, w, h) in faces:
            face_gray = gray[y:y + h, x:x + w]
            roi = preprocess_face_gray(face_gray, IMG_SIZE)
            preds = model.predict(roi, verbose=0)[0]

            # Top-2 predictions
            top2_idx = preds.argsort()[-2:][::-1]
            primary_label = f"{EMOTIONS[top2_idx[0]]}: {preds[top2_idx[0]]:.2f}"
            secondary_label = f"{EMOTIONS[top2_idx[1]]}: {preds[top2_idx[1]]:.2f}"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            label_y = max(y - 10, 15)
            cv2.putText(
                frame,
                primary_label,
                (x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                secondary_label,
                (x, y + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
            )

        cv2.imshow("Emotion Detection (CNN, press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
