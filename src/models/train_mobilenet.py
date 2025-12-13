import os
import yaml
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
import cv2

# ---------------------------------------------------------
# Config and paths
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "src", "config", "config.yaml")

with open(CONFIG_PATH, "r") as f:
    cfg = yaml.safe_load(f)

FER_CSV_PATH = os.path.join(BASE_DIR, cfg["data"]["fer_csv_path"])

NUM_CLASSES = cfg["data"]["num_classes"]
VAL_SIZE = cfg["train"]["val_size"]
TEST_SIZE = cfg["train"]["test_size"]
RANDOM_STATE = cfg["train"]["random_state"]
BATCH_SIZE = cfg["train"]["batch_size"]
EPOCHS = cfg["train"]["epochs"]

# MobileNet input size (keep small for CPU)
IMG_SIZE = 64
BEST_TL_PATH = os.path.join(BASE_DIR, "models", "best_mobilenet.h5")


# ---------------------------------------------------------
# Data loading: FER-2013 -> 64x64 RGB
# ---------------------------------------------------------
def load_fer2013_rgb(img_size=IMG_SIZE):
    df = pd.read_csv(FER_CSV_PATH)
    pixels = df["pixels"].tolist()
    faces = []

    for px in pixels:
        arr = np.fromstring(px, dtype=np.uint8, sep=" ")
        arr = arr.reshape(48, 48)            # original FER-2013 size
        arr = cv2.resize(arr, (img_size, img_size))
        arr = np.stack([arr, arr, arr], axis=-1)  # gray -> RGB
        faces.append(arr)

    faces = np.stack(faces).astype("float32") / 255.0
    labels = df["emotion"].values.astype("int32")
    return faces, labels


# ---------------------------------------------------------
# Build MobileNetV2 transfer-learning model
# ---------------------------------------------------------
def build_mobilenet_model(img_size=IMG_SIZE, num_classes=NUM_CLASSES):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False  # first train classifier head only

    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


# ---------------------------------------------------------
# Main training procedure
# ---------------------------------------------------------
def main():
    print("Loading FER-2013 and converting to 64x64 RGB...")
    X, y = load_fer2013_rgb(IMG_SIZE)

    # Stratified train/val/test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=VAL_SIZE + TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    rel_test = TEST_SIZE / (VAL_SIZE + TEST_SIZE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=rel_test,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Data augmentation
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator()

    train_gen = train_datagen.flow(
        X_train, y_train, batch_size=BATCH_SIZE, shuffle=True
    )
    val_gen = val_datagen.flow(
        X_val, y_val, batch_size=BATCH_SIZE, shuffle=False
    )

    # Build model
    model, base = build_mobilenet_model()

    os.makedirs(os.path.dirname(BEST_TL_PATH), exist_ok=True)

    cb_list = [
        callbacks.ModelCheckpoint(
            BEST_TL_PATH,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    # Phase 1: train head
    print("Training MobileNetV2 head...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=cb_list,
    )

    # Phase 2: fine-tune some base layers
    print("Fine-tuning base model (unfreezing top layers)...")
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history_ft = model.fit(
        train_gen,
        epochs=EPOCHS // 2,
        validation_data=val_gen,
        callbacks=cb_list,
    )

    # Final test evaluation
    print("Evaluating on test set...")
    loss, acc = model.evaluate(X_test, y_test, verbose=1)
    print(f"MobileNet test accuracy: {acc:.4f}, loss: {loss:.4f}")


if __name__ == "__main__":
    main()
