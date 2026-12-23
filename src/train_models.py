
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

# ==========================================
# 1. KONFIGURASI
# ==========================================

SEED = 42
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 20

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "data" / "train"
VAL_DIR = ROOT / "data" / "validation"

CNN_DIR = ROOT / "models" / "custom_cnn"
MOBILENET_DIR = ROOT / "models" / "mobilenetv2"

PLOT_DIR = ROOT / "results" / "plots"
REPORT_DIR = ROOT / "results" / "reports"

for folder in [CNN_DIR, MOBILENET_DIR, PLOT_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. MEMUAT DATASET
# ==========================================

print("\nMemuat dataset training...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

print("\nMemuat dataset validation...")

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)

if NUM_CLASSES != 5:
    raise ValueError("Jumlah kelas harus tepat 5.")

if val_ds.class_names != class_names:
    raise ValueError(
        "Urutan kelas training dan validation berbeda."
    )

print("\nUrutan kelas:", class_names)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# ==========================================
# 3. FUNGSI AUGMENTASI
# ==========================================

def create_augmentation():

    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1)
    ], name="data_augmentation")

# ==========================================
# 4. CALLBACK TRAINING
# ==========================================

def create_callbacks(model_path):

    return [
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),

        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]

# ==========================================
# 5. MEMBANGUN MODEL CUSTOM CNN
# ==========================================

def build_custom_cnn():

    inputs = layers.Input(
        shape=(160, 160, 3)
    )

    x = create_augmentation()(inputs)

    x = layers.Rescaling(1.0 / 255)(x)

    x = layers.Conv2D(
        32, 3, padding="same", activation="relu"
    )(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(
        64, 3, padding="same", activation="relu"
    )(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(
        128, 3, padding="same", activation="relu"
    )(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(
        256, 3, padding="same", activation="relu"
    )(x)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.4)(x)

    x = layers.Dense(
        128, activation="relu"
    )(x)

    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="Custom_CNN"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

# ==========================================
# 6. MEMBANGUN MODEL MOBILENETV2
# ==========================================

def build_mobilenetv2():

    base_model = MobileNetV2(
        input_shape=(160, 160, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = layers.Input(
        shape=(160, 160, 3)
    )

    x = create_augmentation()(inputs)

    x = layers.Lambda(
        preprocess_input,
        name="mobilenet_preprocessing"
    )(x)

    x = base_model(
        x,
        training=False
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="MobileNetV2"
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

# ==========================================
# 7. FUNGSI MENYIMPAN GRAFIK DAN HISTORY
# ==========================================

def save_history(history, model_name):

    history_data = {}

    for key, values in history.history.items():
        history_data[key] = [
            float(value) for value in values
        ]

    history_path = (
        REPORT_DIR / f"{model_name}_history.json"
    )

    with open(history_path, "w") as file:
        json.dump(history_data, file, indent=4)

    best_epoch = int(
        np.argmin(history.history["val_loss"]) + 1
    )

    print(
        f"\nEpoch terbaik {model_name}: {best_epoch}"
    )

    # Grafik akurasi
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title(f"{model_name} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        PLOT_DIR / f"{model_name}_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Grafik loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title(f"{model_name} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        PLOT_DIR / f"{model_name}_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# ==========================================
# 8. TRAINING CUSTOM CNN
# ==========================================

print("\n" + "=" * 50)
print("TRAINING MODEL 1: CUSTOM CNN")
print("=" * 50)

cnn_model = build_custom_cnn()

cnn_model.summary()

cnn_checkpoint = CNN_DIR / "best_model.weights.h5"

cnn_history = cnn_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=create_callbacks(cnn_checkpoint)
)

# Memulihkan bobot terbaik
cnn_model.load_weights(cnn_checkpoint)

# Menyimpan model lengkap
cnn_model.save(
    CNN_DIR / "custom_cnn_model.keras"
)

save_history(
    cnn_history,
    "custom_cnn"
)

print("\nModel Custom CNN berhasil disimpan.")

# ==========================================
# 9. TRAINING MOBILENETV2
# ==========================================

print("\n" + "=" * 50)
print("TRAINING MODEL 2: MOBILENETV2")
print("=" * 50)

mobile_model = build_mobilenetv2()

mobile_model.summary()

mobile_checkpoint = (
    MOBILENET_DIR / "best_model.weights.h5"
)

mobile_history = mobile_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=create_callbacks(mobile_checkpoint)
)

# Memulihkan bobot terbaik
mobile_model.load_weights(mobile_checkpoint)

# Menyimpan model lengkap
mobile_model.save(
    MOBILENET_DIR / "mobilenetv2_model.keras"
)

save_history(
    mobile_history,
    "mobilenetv2"
)

print("\nModel MobileNetV2 berhasil disimpan.")

# ==========================================
# 10. MENYIMPAN INFORMASI KELAS
# ==========================================

with open(
    REPORT_DIR / "class_names.json",
    "w"
) as file:

    json.dump(
        class_names,
        file,
        indent=4
    )

# ==========================================
# 11. VERIFIKASI FILE MODEL
# ==========================================

print("\n" + "=" * 50)
print("VERIFIKASI HASIL TRAINING")
print("=" * 50)

model_files = [
    CNN_DIR / "best_model.weights.h5",
    CNN_DIR / "custom_cnn_model.keras",
    MOBILENET_DIR / "best_model.weights.h5",
    MOBILENET_DIR / "mobilenetv2_model.keras"
]

for model_file in model_files:

    if not model_file.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {model_file}"
        )

    if model_file.stat().st_size == 0:
        raise RuntimeError(
            f"File kosong: {model_file}"
        )

    size_mb = model_file.stat().st_size / (1024 * 1024)

    print(
        f"{model_file.name}: {size_mb:.2f} MB"
    )

print("\n" + "=" * 50)
print("TRAINING KEDUA MODEL SELESAI")
print("=" * 50)

print("Model CNN:", CNN_DIR / "custom_cnn_model.keras")
print(
    "Model MobileNetV2:",
    MOBILENET_DIR / "mobilenetv2_model.keras"
)

print("Grafik tersimpan di:", PLOT_DIR)
print("Riwayat training tersimpan di:", REPORT_DIR)
