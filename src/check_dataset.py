
from datasets import load_dataset
from collections import Counter

DATASET_NAME = "Rapidata/Animals-10"

print("Memuat informasi dataset...")
dataset = load_dataset(DATASET_NAME, split="train")

print("\nJumlah seluruh gambar:", len(dataset))

label_names = dataset.features["label"].names
print("\nDaftar kelas:")
for label in label_names:
    print("-", label)

counts = Counter(dataset["label"])

print("\nJumlah gambar setiap kelas:")
for index, label in enumerate(label_names):
    print(f"{label}: {counts[index]} gambar")

print("\nPemeriksaan lima kelas pilihan:")
selected_classes = [
    "Butterfly",
    "Cat",
    "Dog",
    "Elephant",
    "Horse"
]

for label in selected_classes:
    if label in label_names:
        index = label_names.index(label)
        print(f"{label}: {counts[index]} gambar")
    else:
        print(f"{label}: TIDAK DITEMUKAN")
