import random
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

# ---- settings ----
SEED = 42
COLORS = ["white", "yellow", "red", "orange", "green", "blue"]  # keep in sync with scripts/capture.py
DATA_DIR = Path("data/stickers")
OUT_DIR = Path("training/colors/out")
IMG_SIZE = 32
EPOCHS = 40
BATCH_SIZE = 64
VAL_FRACTION = 0.2


def set_seed():
    random.seed(SEED) # allows for repoducibility or results
    np.random.seed(SEED) 
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()


def load_data():
    """Load every sticker crop. Returns images, labels, and which photo each came from."""
    images, labels, photo_ids = [], [], [] # organized stickers into 3 different lists and then return arrays of them
    for label, color in enumerate(COLORS):
        for path in sorted((DATA_DIR / color).glob("*.png")):
            img = cv2.imread(str(path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # use RGB everywhere
            images.append(img)
            labels.append(label)
            # "red_1733350000000_4" -> photo id "red_1733350000000"
            photo_ids.append(path.stem.rsplit("_", 1)[0])
    return np.array(images, dtype=np.uint8), np.array(labels), np.array(photo_ids)


def split_by_photo(labels, photo_ids): # split the data into training and validation sets
    """Put ~20% of each color's PHOTOS in validation (all 9 stickers of a photo stay together)."""
    rng = random.Random(SEED)
    val_photos = set()
    for label in range(len(COLORS)):
        ids = sorted(set(photo_ids[labels == label]))
        rng.shuffle(ids)
        n_val = max(1, int(len(ids) * VAL_FRACTION))
        val_photos.update(ids[:n_val])
    is_val = np.array([pid in val_photos for pid in photo_ids])
    return ~is_val, is_val


def augment(img, label): # apply random transformations to the image to increase the diversity of the training data
    img = tf.cast(img, tf.float32)
    img = tf.image.random_brightness(img, max_delta=40)
    img = tf.image.random_contrast(img, 0.7, 1.3)
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.rot90(img, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    img = tf.clip_by_value(img, 0, 255)
    return img, label


def build_model(): # build the model
    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = layers.Conv2D(8, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)                       # 16x16
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)                       # 8x8
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(COLORS), activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def main():
    set_seed()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    x, y, photo_ids = load_data()
    train_mask, val_mask = split_by_photo(y, photo_ids)
    x_train, y_train = x[train_mask], y[train_mask]
    x_val, y_val = x[val_mask], y[val_mask]
    print(f"train: {len(x_train)} stickers | val: {len(x_val)} stickers")

    train_ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
                .shuffle(len(x_train), seed=SEED)
                .map(augment)
                .batch(BATCH_SIZE))
    val_ds = (tf.data.Dataset.from_tensor_slices((x_val.astype(np.float32), y_val))
              .batch(BATCH_SIZE))

    model = build_model()
    model.summary()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=8, restore_best_weights=True)])

    # ---- results ----
    preds = model.predict(x_val.astype(np.float32), verbose=0).argmax(axis=1)
    print("\n" + classification_report(y_val, preds, target_names=COLORS, digits=3))
    print("Confusion matrix (rows = true color, columns = predicted):")
    print("        " + " ".join(f"{c[:6]:>6}" for c in COLORS))
    for color, row in zip(COLORS, confusion_matrix(y_val, preds, labels=range(len(COLORS)))):
        print(f"{color:>7} " + " ".join(f"{n:>6}" for n in row))

    model.save(OUT_DIR / "color_model.keras")
    print(f"\nSaved model to {OUT_DIR / 'color_model.keras'}")


if __name__ == "__main__":
    main()