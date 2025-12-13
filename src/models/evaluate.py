import os
import yaml
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

from src.data.data_loader import train_val_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "src", "config", "config.yaml")

with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)

BEST_MODEL_PATH = os.path.join(BASE_DIR, cfg["model"]["best_model_path"])

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def main():
    print("Loading data (test split only)...")
    _, _, X_test, _, _, y_test = train_val_test_split()

    print(f"Test shape: {X_test.shape}, {y_test.shape}")

    print(f"Loading model from {BEST_MODEL_PATH} ...")
    model = load_model(BEST_MODEL_PATH)

    y_test_oh = tf.keras.utils.to_categorical(y_test, num_classes=len(EMOTIONS))

    print("Evaluating on test set...")
    loss, acc = model.evaluate(X_test, y_test_oh, verbose=1)
    print(f"Test accuracy: {acc:.4f}, Test loss: {loss:.4f}")

    print("Generating predictions...")
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = y_test

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=EMOTIONS))

    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
