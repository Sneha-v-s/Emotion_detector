import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def one_hot_labels(y, num_classes):
    return to_categorical(y, num_classes=num_classes)


def make_generators(X_train, y_train, X_val, y_val, batch_size):
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator()

    train_gen = train_datagen.flow(
        X_train, y_train,
        batch_size=batch_size,
        shuffle=True
    )

    val_gen = val_datagen.flow(
        X_val, y_val,
        batch_size=batch_size,
        shuffle=False
    )

    return train_gen, val_gen
