import os
import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "src", "config", "config.yaml")

with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)

FER_CSV_PATH = os.path.join(BASE_DIR, cfg["data"]["fer_csv_path"])
IMG_SIZE = cfg["data"]["img_size"]
VAL_SIZE = cfg["train"]["val_size"]
TEST_SIZE = cfg["train"]["test_size"]
RANDOM_STATE = cfg["train"]["random_state"]


def load_fer2013():
    df = pd.read_csv(FER_CSV_PATH)
    pixels = df["pixels"].tolist()
    faces = []

    for px in pixels:
        arr = np.fromstring(px, dtype=np.uint8, sep=" ")
        arr = arr.reshape(IMG_SIZE, IMG_SIZE)
        faces.append(arr)

    faces = np.stack(faces).astype("float32") / 255.0
    faces = np.expand_dims(faces, -1)

    labels = df["emotion"].values.astype("int32")
    return faces, labels


def train_val_test_split():
    X, y = load_fer2013()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=VAL_SIZE + TEST_SIZE,
        stratify=y, random_state=RANDOM_STATE
    )

    rel_test = TEST_SIZE / (VAL_SIZE + TEST_SIZE)

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_test,
        stratify=y_temp, random_state=RANDOM_STATE
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
