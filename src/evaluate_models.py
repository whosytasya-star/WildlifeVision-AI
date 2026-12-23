
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. KONFIGURASI
# ==========================================

SEED = 42
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32

PROJECT_DIR = Path(__file__).resolve().parent.parent

TEST_DIR = PROJECT_DIR / "data" / "test"

CNN_MODEL_PATH = (
    PROJECT_DIR / "models" / "custom_cnn" / "custom_cnn_model.keras"
)

MOBILENET_MODEL_PATH = (
    PROJECT_DIR / "models" / "mobilenetv2" / "mobilenetv2_model.keras"
)

CLASS_NAMES_PATH = (
    PROJECT_DIR / "results" / "reports" / "class_names.json"
)

PLOT_DIR = PROJECT_DIR / "results" / "plots"
REPORT_DIR = PROJECT_DIR / "results" / "reports"

PLOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. MEMUAT NAMA KELAS
# ==========================================

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

print("Daftar kelas:", class_names)


# ==========================================
# 3. MEMUAT DATA TEST
# ==========================================

print("\nMemuat dataset test...")

test_dataset = keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

test_class_names = test_dataset.class_names

if test_class_names != class_names:
    raise ValueError(
        "Urutan kelas pada dataset test berbeda dengan class_names.json!"
    )

print("\nUrutan kelas:", test_class_names)

# Optimasi pemuatan data
test_dataset = test_dataset.prefetch(
    buffer_size=tf.data.AUTOTUNE
)

# Mengambil label sebenarnya
y_true = np.concatenate([
    labels.numpy()
    for _, labels in test_dataset
])


# ==========================================
# 4. FUNGSI EVALUASI MODEL
# ==========================================

def evaluate_model(model_name, model_path):

    print("\n" + "=" * 55)
    print("EVALUASI:", model_name)
    print("=" * 55)

    # Memuat model yang sudah dilatih
    model = keras.models.load_model(
        model_path,
        compile=False,
        safe_mode=False,
        custom_objects={ 
            "preprocess_input": preprocess_input
        }
    )

    # Menyiapkan konfigurasi evaluasi
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Menghitung test loss dan test accuracy
    test_loss, test_accuracy = model.evaluate(
        test_dataset,
        verbose=1
    )

    # Prediksi seluruh gambar test
    predictions = model.predict(
        test_dataset,
        verbose=1
    )

    y_pred = np.argmax(predictions, axis=1)

    # Menghitung accuracy
    accuracy = accuracy_score(y_true, y_pred)

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    # Menampilkan hasil evaluasi
    print("\nHasil Evaluasi:")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(report_text)

    print("\nConfusion Matrix:")
    print(cm)

    # Menyimpan classification report
    report_path = REPORT_DIR / f"{model_name}_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Menyimpan classification report versi teks
    text_path = REPORT_DIR / f"{model_name}_report.txt"

    with open(text_path, "w", encoding="utf-8") as file:
        file.write(report_text)

    # Menyimpan confusion matrix
    fig, ax = plt.subplots(figsize=(9, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        cmap="Blues",
        values_format="d",
        ax=ax,
        xticks_rotation=45
    )

    ax.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    cm_path = PLOT_DIR / f"{model_name}_confusion_matrix.png"

    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Mengembalikan hasil evaluasi
    return {
        "model": model_name,
        "test_loss": float(test_loss),
        "test_accuracy": float(accuracy),
        "test_accuracy_percent": float(accuracy * 100),
        "classification_report": report,
        "confusion_matrix": cm.tolist()
    }


# ==========================================
# 5. EVALUASI CUSTOM CNN
# ==========================================

cnn_results = evaluate_model(
    "custom_cnn",
    CNN_MODEL_PATH
)


# ==========================================
# 6. EVALUASI MOBILENETV2
# ==========================================

mobilenet_results = evaluate_model(
    "mobilenetv2",
    MOBILENET_MODEL_PATH
)


# ==========================================
# 7. PERBANDINGAN KEDUA MODEL
# ==========================================

print("\n" + "=" * 55)
print("PERBANDINGAN HASIL EVALUASI")
print("=" * 55)

comparison = {
    "Custom CNN": {
        "test_accuracy": cnn_results["test_accuracy_percent"],
        "test_loss": cnn_results["test_loss"]
    },
    "MobileNetV2": {
        "test_accuracy": mobilenet_results["test_accuracy_percent"],
        "test_loss": mobilenet_results["test_loss"]
    }
}

print(f"\nCustom CNN Accuracy : "
      f"{cnn_results['test_accuracy_percent']:.2f}%")

print(f"MobileNetV2 Accuracy: "
      f"{mobilenet_results['test_accuracy_percent']:.2f}%")

# Menentukan model dengan akurasi test tertinggi
if (
    cnn_results["test_accuracy"]
    > mobilenet_results["test_accuracy"]
):
    best_model = "Custom CNN"

elif (
    mobilenet_results["test_accuracy"]
    > cnn_results["test_accuracy"]
):
    best_model = "MobileNetV2"

else:
    best_model = "Keduanya memiliki akurasi sama"

comparison["best_model_based_on_test_accuracy"] = best_model

print("\nModel dengan test accuracy tertinggi:", best_model)

# Menyimpan hasil perbandingan
comparison_path = REPORT_DIR / "model_comparison.json"

with open(comparison_path, "w", encoding="utf-8") as file:
    json.dump(
        comparison,
        file,
        indent=4,
        ensure_ascii=False
    )


# ==========================================
# 8. SELESAI
# ==========================================

print("\n" + "=" * 55)
print("EVALUASI KEDUA MODEL SELESAI")
print("=" * 55)

print("\nLaporan tersimpan di:", REPORT_DIR)
print("Grafik tersimpan di:", PLOT_DIR)
