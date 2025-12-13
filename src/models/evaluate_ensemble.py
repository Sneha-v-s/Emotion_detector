import os
import yaml
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.data.data_loader import train_val_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "src", "config", "config.yaml")

with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)

CNN_PATH = os.path.join(BASE_DIR, cfg["model"]["best_model_path"])          # models/best_model.h5
TL_PATH  = os.path.join(BASE_DIR, "models", "best_mobilenet.h5")           # transfer-learning model

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def preprocess_gray_batch(X):
    # X is already (N,48,48,1) float32 in [0,1] from train_val_test_split
    return X


def preprocess_rgb_batch(X48):
    # X48: (N,48,48,1) → (N,64,64,3) for MobileNet
    import cv2
    X48 = (X48 * 255.0).astype("uint8")
    N = X48.shape[0]
    X64 = np.zeros((N, 64, 64, 3), dtype="float32")
    for i in range(N):
        g = X48[i, :, :, 0]
        g_resized = cv2.resize(g, (64, 64))
        rgb = np.stack([g_resized, g_resized, g_resized], axis=-1)
        X64[i] = rgb / 255.0
    return X64


def main():
    print("Loading test split...")
    _, _, X_test, _, _, y_test = train_val_test_split()  # X_test: (N,48,48,1), y_test: int labels

    print(f"Test shape: {X_test.shape}, {y_test.shape}")

    print(f"Loading CNN model from {CNN_PATH}")
    cnn_model = tf.keras.models.load_model(CNN_PATH)

    print(f"Loading TL model from {TL_PATH}")
    tl_model = tf.keras.models.load_model(TL_PATH)

    # Prepare inputs for both models
    X_cnn = preprocess_gray_batch(X_test)
    X_tl  = preprocess_rgb_batch(X_test)

    print("Predicting with CNN...")
    p1 = cnn_model.predict(X_cnn, verbose=0)  # (N,7)

    print("Predicting with MobileNet...")
    p2 = tl_model.predict(X_tl, verbose=0)    # (N,7)

    # Simple average ensemble
    preds = (p1 + p2) / 2.0
    y_pred = np.argmax(preds, axis=1)
    y_true = y_test

    print("\nEnsemble classification report:")
    print(classification_report(y_true, y_pred, target_names=EMOTIONS))

    print("Ensemble confusion matrix:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
