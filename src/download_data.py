
from datasets import load_dataset
from collections import Counter
from pathlib import Path
from PIL import Image
import random

# ==========================================
# 1. KONFIGURASI DATASET
# ==========================================

DATASET_NAME = "Rapidata/Animals-10"

SELECTED_CLASSES = [
    "Butterfly",
    "Cat",
    "Dog",
    "Elephant",
    "Horse"
]

SAMPLES_PER_CLASS = 1037
RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# ==========================================
# 2. CEK FOLDER OUTPUT
# ==========================================

if DATA_DIR.exists() and any(DATA_DIR.iterdir()):
    raise FileExistsError(
        f"Folder {DATA_DIR} sudah berisi file. "
        "Jangan menimpa data yang sudah ada. "
        "Periksa folder data terlebih dahulu."
    )

# ==========================================
# 3. MEMUAT DATASET
# ==========================================

print("Memuat dataset dari Hugging Face...")
dataset = load_dataset(DATASET_NAME, split="train")

print("Jumlah seluruh data:", len(dataset))
print("Kolom dataset:", dataset.column_names)

if "image" not in dataset.column_names:
    raise ValueError("Kolom 'image' tidak ditemukan.")

if "label" not in dataset.column_names:
    raise ValueError("Kolom 'label' tidak ditemukan.")

label_names = dataset.features["label"].names
label_counts = Counter(dataset["label"])

# ==========================================
# 4. MEMERIKSA JUMLAH GAMBAR
# ==========================================

print("\nMemeriksa jumlah gambar setiap kelas...")

for class_name in SELECTED_CLASSES:
    if class_name not in label_names:
        raise ValueError(f"Kelas {class_name} tidak ditemukan.")

    label_id = label_names.index(class_name)
    available = label_counts[label_id]

    print(f"{class_name}: {available} gambar")

    if available < SAMPLES_PER_CLASS:
        raise ValueError(
            f"Jumlah {class_name} tidak mencukupi."
        )

# ==========================================
# 5. MEMILIH 1037 GAMBAR PER KELAS
# ==========================================

random.seed(RANDOM_SEED)

split_indices = {
    "train": [],
    "validation": [],
    "test": []
}

for class_name in SELECTED_CLASSES:

    label_id = label_names.index(class_name)

    class_indices = [
        i for i, label in enumerate(dataset["label"])
        if label == label_id
    ]

    random.shuffle(class_indices)

    selected_indices = class_indices[:SAMPLES_PER_CLASS]

    # Pembagian 726 : 155 : 156
    split_indices["train"].extend(selected_indices[:726])
    split_indices["validation"].extend(
        selected_indices[726:881]
    )
    split_indices["test"].extend(
        selected_indices[881:1037]
    )

# ==========================================
# 6. MENYIMPAN GAMBAR
# ==========================================

print("\nMulai menyimpan gambar...")

saved_counts = Counter()

for split_name, indices in split_indices.items():

    random.shuffle(indices)

    for number, index in enumerate(indices, start=1):

        label_id = dataset[index]["label"]
        class_name = label_names[label_id]

        image = dataset[index]["image"]

        if image is None:
            raise ValueError(
                f"Gambar kosong pada indeks {index}"
            )

        image = image.convert("RGB")

        output_folder = DATA_DIR / split_name / class_name
        output_folder.mkdir(parents=True, exist_ok=True)

        image_name = f"{class_name}_{index}.jpg"
        output_path = output_folder / image_name

        image.save(output_path, format="JPEG", quality=95)

        saved_counts[(split_name, class_name)] += 1

    print(
        f"Selesai menyimpan bagian {split_name}: "
        f"{len(indices)} gambar"
    )

# ==========================================
# 7. VERIFIKASI HASIL
# ==========================================

print("\n========== HASIL DATASET ==========")

total_saved = 0

for split_name in ["train", "validation", "test"]:

    split_total = 0
    print(f"\n{split_name.upper()}")

    for class_name in SELECTED_CLASSES:

        count = saved_counts[(split_name, class_name)]
        split_total += count

        print(f"{class_name}: {count} gambar")

    print("Total:", split_total)
    total_saved += split_total

print("\nTotal seluruh gambar:", total_saved)

if total_saved != 5185:
    raise RuntimeError(
        f"Jumlah gambar tidak sesuai: {total_saved}"
    )

print("\nDATASET BERHASIL DISIMPAN DAN DIVERIFIKASI!")
