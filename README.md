
# 🦋 WildlifeVision AI

### Klasifikasi Gambar Hewan Menggunakan Deep Learning dengan Custom CNN dan MobileNetV2

![Python](https://img.shields.io/badge/Python-3.12.10-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16.1-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3-red?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-5%2C185%20Images-8B5CF6)
![Models](https://img.shields.io/badge/Deep%20Learning%20Models-2-blue)

<div align="center">

### Mengenali Berbagai Jenis Hewan dengan Kecerdasan Buatan

**Klasifikasi · Analisis · Eksplorasi**

</div>

---

## 📋 Daftar Isi

- [Gambaran Umum](#-gambaran-umum)
- [Dataset](#-dataset)
- [Preprocessing Data](#-preprocessing-data)
- [Arsitektur Model](#-arsitektur-model)
- [Perbandingan Performa Model](#-perbandingan-performa-model)
- [Performa Setiap Kelas](#-performa-setiap-kelas)
- [Analisis Kesalahan](#-analisis-kesalahan)
- [Perbandingan Model Secara Keseluruhan](#-perbandingan-model-secara-keseluruhan)
- [Fitur Aplikasi](#-fitur-aplikasi)
- [Instalasi](#-instalasi)
- [Cara Penggunaan](#-cara-penggunaan)
- [Demo Aplikasi](#-demo-aplikasi)
- [Struktur Proyek](#-struktur-proyek)
- [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
- [Pengembangan Selanjutnya](#-pengembangan-selanjutnya)
- [Referensi](#-referensi)
- [Kontributor](#-kontributor)
- [Lisensi](#-lisensi)
- [Ucapan Terima Kasih](#-ucapan-terima-kasih)
- [Kontak](#-kontak)
- [Statistik Proyek](#-statistik-proyek)

---

## 🎯 Gambaran Umum

**WildlifeVision AI** merupakan proyek klasifikasi gambar berbasis Deep Learning yang dikembangkan untuk mengenali lima kategori hewan, yaitu Butterfly (Kupu-kupu), Cat (Kucing), Dog (Anjing), Elephant (Gajah), dan Horse (Kuda).

Proyek ini menggunakan dua arsitektur Deep Learning, yaitu Custom Convolutional Neural Network (CNN) dan MobileNetV2. Kedua model tersebut dilatih dan diuji untuk mengetahui perbedaan performanya dalam mengklasifikasikan gambar hewan.

WildlifeVision AI juga dilengkapi dengan aplikasi web interaktif yang dibangun menggunakan Streamlit. Pengguna dapat mengunggah satu gambar hewan, kemudian sistem akan memproses gambar menggunakan kedua model secara bersamaan. Aplikasi menampilkan hasil prediksi, nilai confidence, dan probabilitas setiap kelas dari masing-masing model sehingga pengguna dapat membandingkan hasil klasifikasinya.

### 🎓 Informasi Proyek

- **Pengembang:** Tasya Maharani Savitri
- **Institusi:** Universitas Muhammadiyah Malang
- **Mata Kuliah:** Pembelajaran Mesin
- **Jenis Proyek:** Ujian Akhir Praktikum (UAP)
- **Tema:** Nature
- **Jenis Data:** Image Classification
- **Nama Proyek:** WildlifeVision AI

### 🌟 Keunggulan Proyek

- Menggunakan lima kategori klasifikasi hewan.
- Menggunakan dataset seimbang sebanyak 5.185 gambar.
- Mengimplementasikan dua model Deep Learning, yaitu Custom CNN dan MobileNetV2.
- Melakukan evaluasi menggunakan Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix.
- MobileNetV2 memperoleh akurasi pengujian sebesar 97,69%.
- Custom CNN memperoleh akurasi pengujian sebesar 32,44% sebagai model pembanding.
- Memiliki aplikasi klasifikasi gambar interaktif berbasis Streamlit.
- Menguji satu gambar menggunakan kedua model secara bersamaan.
- Menampilkan hasil prediksi, confidence, dan probabilitas lima kelas dari setiap model.
- Menyediakan perbandingan hasil prediksi Custom CNN dan MobileNetV2.
- Menggunakan tampilan responsif yang dapat menyesuaikan ukuran layar desktop, tablet, dan ponsel.
- Menggunakan tema warna Forest & Natural Cream untuk memberikan tampilan aplikasi yang konsisten dan nyaman dilihat.

> WildlifeVision AI merupakan aplikasi prototipe klasifikasi gambar yang hanya mendukung lima kategori hewan sesuai dengan kelas yang digunakan selama proses pelatihan model.

---

## 📊 Dataset

### Informasi Dataset

| Atribut | Keterangan |
|---|---|
| Dataset | Animals-10 |
| Sumber | [Hugging Face – Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10) |
| Kelas yang Digunakan | 5 |
| Total Gambar | 5.185 |
| Gambar per Kelas | 1.037 |
| Data Training | 3.630 |
| Data Validation | 775 |
| Data Testing | 780 |
| Distribusi Dataset | Seimbang |
| Ukuran Input Model | 160 × 160 × 3 |
| Format Warna | RGB |

### Kategori Hewan yang Digunakan

Proyek ini menggunakan lima kategori hewan sebagai target klasifikasi.

| No. | Kelas | Keterangan |
|---:|---|---|
| 1 | Butterfly | Gambar kupu-kupu |
| 2 | Cat | Gambar kucing |
| 3 | Dog | Gambar anjing |
| 4 | Elephant | Gambar gajah |
| 5 | Horse | Gambar kuda |

### Distribusi Dataset

Setiap kategori memiliki jumlah gambar yang sama, yaitu 1.037 gambar.

| Kelas | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| Butterfly | 726 | 155 | 156 | 1.037 |
| Cat | 726 | 155 | 156 | 1.037 |
| Dog | 726 | 155 | 156 | 1.037 |
| Elephant | 726 | 155 | 156 | 1.037 |
| Horse | 726 | 155 | 156 | 1.037 |
| **Total** | **3.630** | **775** | **780** | **5.185** |

### 📈 Visualisasi Pembagian Dataset

```text
Training      70%  3.630 gambar
Validation    15%    775 gambar
Testing       15%    780 gambar
```

### ⚖️ Keseimbangan Dataset

Dataset yang digunakan memiliki jumlah gambar yang sama pada setiap kategori hewan. Dengan demikian, tidak terdapat satu kelas yang memiliki jumlah data jauh lebih banyak dibandingkan kelas lainnya.

Pembagian dataset dilakukan menjadi tiga bagian, yaitu training, validation, dan testing. Data testing dipisahkan dari proses pelatihan agar dapat digunakan untuk mengukur kemampuan model dalam mengklasifikasikan gambar yang belum digunakan saat pelatihan.

---

## ⚙️ Preprocessing Data

Kedua model menggunakan pembagian dataset dan urutan kelas yang sama agar hasil perbandingan performanya dapat dilakukan secara konsisten.

### Tahapan Preprocessing

```text
Dataset Animals-10
       ↓
Memilih Lima Kategori Hewan
       ↓
Mengambil 1.037 Gambar per Kelas
       ↓
Membagi Dataset
       ↓
Training / Validation / Testing
       ↓
Mengubah Ukuran Gambar menjadi 160 × 160
       ↓
Mengubah Gambar ke Format RGB
       ↓
Image Augmentation
       ↓
Pelatihan dan Evaluasi Model
```

### Konfigurasi Preprocessing

| Parameter | Konfigurasi |
|---|---|
| Ukuran Gambar | 160 × 160 piksel |
| Batch Size | 32 |
| Random Seed | 42 |
| Color Mode | RGB |
| Label Mode | Integer |
| Training Shuffle | Aktif |
| Validation Shuffle | Tidak aktif |
| Image Augmentation | Random Flip, Rotation, Zoom |

### Image Augmentation

Pada proses pelatihan, digunakan Image Augmentation untuk memberikan variasi pada gambar sehingga model dapat mempelajari pola visual dari berbagai bentuk gambar.

Teknik augmentation yang digunakan meliputi:

- **RandomFlip:** Membalik gambar secara horizontal secara acak.
- **RandomRotation:** Memutar gambar secara acak dengan faktor 0,08.
- **RandomZoom:** Memperbesar atau memperkecil gambar secara acak dengan faktor 0,1.

Penerapan teknik tersebut membantu memberikan variasi data selama proses training.

### Proses Pemuatan Data

Gambar dimuat menggunakan fungsi `image_dataset_from_directory` dari TensorFlow.

Data training, validation, dan testing dimuat dalam bentuk batch. Proses prefetching juga digunakan untuk membantu meningkatkan efisiensi pemuatan data.

---

## 🏗️ Arsitektur Model

Proyek ini membandingkan dua arsitektur Deep Learning untuk mengetahui kemampuan masing-masing model dalam melakukan klasifikasi gambar hewan.

### 1️⃣ Custom CNN (Convolutional Neural Network)

Custom CNN merupakan model dasar yang dibangun dari awal tanpa menggunakan pretrained weights dari ImageNet.

Model ini mempelajari pola dan karakteristik visual secara langsung berdasarkan gambar yang terdapat pada dataset training.

**Gambaran Arsitektur:**

```text
Input (160 × 160 × 3)
       ↓
Image Augmentation
       ↓
Rescaling (1 / 255)
       ↓
Conv2D (32 filters, ReLU)
       ↓
MaxPooling2D
       ↓
Conv2D (64 filters, ReLU)
       ↓
MaxPooling2D
       ↓
Conv2D (128 filters, ReLU)
       ↓
MaxPooling2D
       ↓
Conv2D (256 filters, ReLU)
       ↓
GlobalAveragePooling2D
       ↓
Dropout (0.4)
       ↓
Dense (128, ReLU)
       ↓
Dropout (0.3)
       ↓
Dense (5, Softmax)
       ↓
Hasil Prediksi Kelas Hewan
```

**Karakteristik Model:**

- Menggunakan empat lapisan convolutional.
- Jumlah filter meningkat dari 32, 64, 128, hingga 256.
- Menggunakan fungsi aktivasi ReLU.
- Menggunakan Max Pooling untuk mengurangi ukuran fitur.
- Menggunakan Global Average Pooling.
- Menggunakan Dropout untuk membantu mengurangi overfitting.
- Menggunakan Softmax pada lapisan output untuk menghasilkan lima kategori klasifikasi.

**Konfigurasi Pelatihan:**

| Parameter | Nilai |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Sparse Categorical Crossentropy |
| Maksimal Epoch | 20 |
| Batch Size | 32 |
| Early Stopping | Patience 5 |
| Reduce Learning Rate | Factor 0.2 |

**Jumlah Parameter Model:**

- Total parameter: 421.957.
- Epoch terbaik: 2.
- Akurasi validation terbaik: 33,81%.

Custom CNN digunakan sebagai model pembanding dasar untuk mengetahui performa arsitektur yang dilatih dari awal.


### 2️⃣ MobileNetV2 (Transfer Learning)

MobileNetV2 merupakan arsitektur Convolutional Neural Network yang telah dilatih sebelumnya menggunakan dataset ImageNet.

Pada proyek ini, MobileNetV2 digunakan sebagai feature extractor untuk mengambil karakteristik visual dari gambar. Selanjutnya, ditambahkan lapisan klasifikasi khusus yang disesuaikan dengan lima kategori hewan.

**Gambaran Arsitektur:**

```text
Input (160 × 160 × 3)
       ↓
Image Augmentation
       ↓
MobileNetV2 Preprocessing
       ↓
MobileNetV2 (ImageNet Pretrained)
       ↓
GlobalAveragePooling2D
       ↓
Dropout (0.3)
       ↓
Dense (5, Softmax)
       ↓
Hasil Prediksi Kelas Hewan
```

**Strategi Transfer Learning:**

- Memuat MobileNetV2 dengan pretrained weights dari ImageNet.
- Menghilangkan bagian classification head bawaan.
- Membekukan lapisan dasar MobileNetV2.
- Menambahkan Global Average Pooling.
- Menambahkan Dropout untuk regularisasi.
- Menambahkan Dense output layer dengan lima neuron.
- Melatih bagian klasifikasi menggunakan dataset gambar hewan.

**Konfigurasi Pelatihan:**

| Parameter | Nilai |
|---|---|
| Base Model | MobileNetV2 |
| Pretrained Weights | ImageNet |
| Status Base Model | Frozen |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Sparse Categorical Crossentropy |
| Maksimal Epoch | 20 |
| Batch Size | 32 |
| Early Stopping | Patience 5 |

**Jumlah Parameter Model:**

- Total parameter: 2.264.389.
- Trainable parameters: 6.405.
- Non-trainable parameters: 2.257.984.
- Epoch terbaik: 17.
- Akurasi validation terbaik: 98,19%.

MobileNetV2 dipilih sebagai model utama karena menghasilkan performa yang jauh lebih baik pada data testing dibandingkan Custom CNN.

---

## 📊 Perbandingan Performa Model

### 🏆 Performa Model Secara Keseluruhan

Kedua model dievaluasi menggunakan data testing yang sama, yaitu sebanyak 780 gambar.

| Model | Test Accuracy | Test Loss | Best Validation Accuracy |
|---|---:|---:|---:|
| Custom CNN | 32,44% | 1,5207 | 33,81% |
| **MobileNetV2** | **97,69%** | **0,0828** | **98,19%** |

### 📈 Perbandingan Akurasi Testing

```text
MobileNetV2  ███████████████████████████████████████  97,69%
Custom CNN   █████████████                            32,44%
```

MobileNetV2 memperoleh akurasi testing sebesar 97,69%, lebih tinggi 65,25 poin persentase dibandingkan Custom CNN.

Hasil tersebut menunjukkan bahwa penggunaan pretrained feature extractor pada MobileNetV2 mampu menghasilkan representasi visual yang lebih baik untuk tugas klasifikasi ini dibandingkan Custom CNN berdasarkan konfigurasi pelatihan yang digunakan.

### 📉 Visualisasi Training

#### Custom CNN

![Custom CNN Accuracy](results/plots/custom_cnn_accuracy.png)

![Custom CNN Loss](results/plots/custom_cnn_loss.png)

#### MobileNetV2

![MobileNetV2 Accuracy](results/plots/mobilenetv2_accuracy.png)

![MobileNetV2 Loss](results/plots/mobilenetv2_loss.png)

Grafik accuracy dan loss digunakan untuk melihat perkembangan performa model selama proses training dan validation pada setiap epoch.

---

## 🎯 Performa Setiap Kelas

Classification Report digunakan untuk mengetahui nilai Precision, Recall, F1-Score, dan jumlah data pada setiap kategori hewan.

### Custom CNN

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Butterfly | 0,39 | 0,89 | 0,54 | 156 |
| Cat | 0,41 | 0,42 | 0,42 | 156 |
| Dog | 0,00 | 0,00 | 0,00 | 156 |
| Elephant | 0,00 | 0,00 | 0,00 | 156 |
| Horse | 0,20 | 0,31 | 0,24 | 156 |
| **Macro Average** | **0,20** | **0,32** | **0,24** | **780** |
| **Weighted Average** | **0,20** | **0,32** | **0,24** | **780** |

### MobileNetV2

| Kelas | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Butterfly | 0,97 | 1,00 | 0,99 | 156 |
| Cat | 0,99 | 0,97 | 0,98 | 156 |
| Dog | 0,97 | 0,96 | 0,96 | 156 |
| Elephant | 0,98 | 0,98 | 0,98 | 156 |
| Horse | 0,97 | 0,97 | 0,97 | 156 |
| **Macro Average** | **0,98** | **0,98** | **0,98** | **780** |
| **Weighted Average** | **0,98** | **0,98** | **0,98** | **780** |

### Interpretasi Hasil

MobileNetV2 menunjukkan performa yang konsisten pada kelima kategori hewan.

Kelas Butterfly memperoleh Recall sebesar 1,00, yang berarti seluruh 156 gambar Butterfly pada data testing berhasil dikenali dengan benar.

Empat kategori lainnya juga menghasilkan F1-Score antara 0,96 hingga 0,98.

Sebaliknya, Custom CNN masih mengalami kesulitan dalam mengenali kategori Dog dan Elephant. Kedua kelas tersebut memperoleh Recall sebesar 0,00 sehingga menurunkan performa keseluruhan model.

---

## 🔍 Analisis Kesalahan

### Confusion Matrix

Confusion Matrix digunakan untuk membandingkan label sebenarnya dengan hasil prediksi model.

- Baris menunjukkan kategori hewan sebenarnya.
- Kolom menunjukkan kategori hewan hasil prediksi.
- Nilai diagonal menunjukkan jumlah prediksi yang benar.
- Nilai di luar diagonal menunjukkan jumlah prediksi yang salah.

### Custom CNN

```text
[[139   3   2   0  12]
 [ 26  66   6   0  58]
 [ 55  52   0   0  49]
 [ 51  26   6   0  73]
 [ 90  14   4   0  48]]
```

**Visualisasi Confusion Matrix Custom CNN:**

![Custom CNN Confusion Matrix](results/plots/custom_cnn_confusion_matrix.png)

Custom CNN berhasil mengklasifikasikan 253 dari 780 gambar testing dengan benar, sedangkan 527 gambar lainnya salah diklasifikasikan.

Model mengalami kesulitan terutama pada kategori Dog dan Elephant. Hal ini menunjukkan bahwa arsitektur baseline tersebut belum mampu mempelajari karakteristik visual yang cukup baik untuk membedakan seluruh kategori hewan.

### MobileNetV2

```text
[[156   0   0   0   0]
 [  1 151   4   0   0]
 [  1   2 150   1   2]
 [  1   0   0 153   2]
 [  1   0   1   2 152]]
```

**Visualisasi Confusion Matrix MobileNetV2:**

![MobileNetV2 Confusion Matrix](results/plots/mobilenetv2_confusion_matrix.png)

MobileNetV2 berhasil mengklasifikasikan 762 dari 780 gambar testing dengan benar, sedangkan 18 gambar lainnya salah diklasifikasikan.

Hasil tersebut menunjukkan bahwa MobileNetV2 memiliki kemampuan klasifikasi yang baik dan konsisten pada kelima kategori hewan.

### Ringkasan Kesalahan

| Model | Prediksi Benar | Prediksi Salah |
|---|---:|---:|
| Custom CNN | 253 | 527 |
| **MobileNetV2** | **762** | **18** |

### ⚠️ Batasan Evaluasi

Walaupun MobileNetV2 memperoleh akurasi testing yang tinggi, hasil tersebut tetap harus dipahami sesuai dengan ruang lingkup dataset dan lima kategori yang digunakan.

Aplikasi ini hanya dirancang untuk memprediksi kategori Butterfly, Cat, Dog, Elephant, dan Horse.

Apabila pengguna mengunggah gambar di luar kategori tersebut, model tetap dapat memberikan salah satu dari lima prediksi karena saat ini belum terdapat kategori khusus untuk gambar yang tidak dikenali.

Nilai confidence merupakan skor keluaran model dan bukan jaminan bahwa hasil klasifikasi selalu benar.

---

## 📊 Perbandingan Model Secara Keseluruhan

### Kelebihan dan Kekurangan

| Model | Kelebihan | Kekurangan |
|---|---|---|
| Custom CNN | Dibangun dari awal dan menjadi model pembanding dasar | Akurasi testing rendah dan performa beberapa kelas masih lemah |
| **MobileNetV2** | Akurasi testing tinggi, F1-Score setiap kelas baik, menggunakan fitur pretrained ImageNet | Menggunakan pretrained backbone dan memiliki total parameter lebih banyak |

### 🏆 Pemilihan Model

**Model Terpilih: MobileNetV2**

MobileNetV2 dipilih sebagai model utama WildlifeVision AI berdasarkan beberapa pertimbangan:

1. Memperoleh akurasi testing sebesar 97,69%.
2. Memperoleh akurasi validation sebesar 98,19%.
3. Menghasilkan Macro F1-Score sekitar 0,98.
4. Memiliki performa yang konsisten pada kelima kategori hewan.
5. Menghasilkan jumlah kesalahan prediksi yang jauh lebih sedikit dibandingkan Custom CNN.

Custom CNN tetap digunakan sebagai model pembanding untuk mengetahui perbedaan performa antara model yang dilatih dari awal dan model yang menggunakan pendekatan Transfer Learning.

---

## 🎨 Fitur Aplikasi

WildlifeVision AI menyediakan aplikasi Streamlit interaktif untuk melakukan klasifikasi gambar hewan menggunakan dua model Deep Learning.

### 🏠 Dashboard Utama

- Menampilkan pengenalan WildlifeVision AI.
- Menampilkan informasi lima kategori hewan.
- Menampilkan informasi kedua model yang digunakan.
- Menampilkan informasi akurasi hasil evaluasi model.

### 📸 Klasifikasi Gambar AI

- Mengunggah gambar dengan format JPG, JPEG, atau PNG.
- Mengubah gambar yang diunggah ke format RGB.
- Mengubah ukuran gambar menjadi 160 × 160 piksel.
- Memproses satu gambar menggunakan MobileNetV2 dan Custom CNN.
- Menampilkan hasil prediksi kategori hewan dari masing-masing model.
- Menampilkan nilai confidence hasil prediksi dari kedua model.

### 🧠 Prediksi Menggunakan Dua Model

Aplikasi menjalankan dua model pada gambar yang sama:

**1. MobileNetV2**

- Menggunakan model MobileNetV2 yang telah dilatih.
- Menampilkan kelas hewan hasil prediksi.
- Menampilkan nilai confidence.
- Menampilkan probabilitas dari lima kelas.

**2. Custom CNN**

- Menggunakan model Custom CNN yang telah dilatih.
- Menampilkan kelas hewan hasil prediksi.
- Menampilkan nilai confidence.
- Menampilkan probabilitas dari lima kelas.

### 📊 Perbandingan Hasil Prediksi

- Menampilkan hasil prediksi MobileNetV2 dan Custom CNN.
- Menampilkan confidence dari masing-masing model.
- Menampilkan test accuracy kedua model sebagai informasi evaluasi dataset.
- Menunjukkan apakah kedua model menghasilkan kelas prediksi yang sama atau berbeda.

Kedua model dapat menghasilkan prediksi yang berbeda karena memiliki arsitektur dan kemampuan pembelajaran fitur yang berbeda. Hasil prediksi tetap ditampilkan sesuai keluaran masing-masing model tanpa mengubah hasil klasifikasi.

### 🐾 Kategori Hewan

Aplikasi menyediakan informasi mengenai lima kategori yang didukung:

- Butterfly
- Cat
- Dog
- Elephant
- Horse

### 🎨 Desain Antarmuka dan Tema Warna

Aplikasi menggunakan custom CSS dengan tema **Forest & Natural Cream** yang menggabungkan warna hijau alami dan warna krem.

Palet warna yang digunakan:

| Elemen | Warna | Kode |
|---|---|---|
| Background Utama | Natural Cream | `#F7F5EC` |
| Background Sidebar | Soft Green | `#E8F0E5` |
| Primary / Forest Green | Forest Green | `#244F3D` |
| Secondary / Olive Green | Olive Green | `#66806D` |
| Border | Soft Green Border | `#D6E3D1` |
| Primary Button Hover | Forest Green Hover | `#386B50` |
| Primary Button Text | White | `#FFFFFF` |

Tema warna tersebut diterapkan untuk menciptakan tampilan yang konsisten, dengan tombol utama berwarna hijau dan teks putih agar mudah dibaca.

### 📱 Tampilan Responsif

Aplikasi menggunakan custom CSS dan penyesuaian layout responsif agar tampilannya dapat menyesuaikan ukuran layar yang berbeda.

Tampilan aplikasi telah diuji pada ukuran layar ponsel, tablet, dan desktop.

### ℹ️ Informasi Proyek

- Latar belakang dan tujuan proyek.
- Informasi dataset.
- Informasi kedua model.
- Batasan klasifikasi.
- Petunjuk penggunaan aplikasi.

---

## 🚀 Instalasi

### Persyaratan

- Python 3.12.10.
- Git.
- pip.
- Visual Studio Code.
- Ruang penyimpanan yang cukup untuk package Python dan file model.

### Langkah 1: Clone Repository

Gunakan URL repository GitHub berikut untuk mengunduh proyek:

```bash
git clone https://github.com/whosytasya-star/WildlifeVision-AI.git
cd WildlifeVision-AI
```

### Langkah 2: Membuat Virtual Environment

Gunakan perintah berikut pada Windows PowerShell:

```powershell
python -m venv .venv
```

### Langkah 3: Mengaktifkan Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Langkah 4: Menginstal Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Langkah 5: Memastikan File Model Tersedia

Pastikan file kedua model tersedia pada folder berikut:

```text
models/
├── custom_cnn/
│   └── custom_cnn_model.keras
│
└── mobilenetv2/
    └── mobilenetv2_model.keras
```

File model tersebut diperlukan untuk menjalankan aplikasi dan memuat hasil pelatihan kedua arsitektur.

Dataset gambar tidak disertakan dalam repository. Dataset dapat diperoleh melalui sumber yang dicantumkan pada bagian Dataset. Dataset diperlukan apabila ingin menjalankan ulang proses training dan evaluasi.

### Langkah 6: Menjalankan Aplikasi Streamlit

```powershell
python -m streamlit run app.py
```

Buka alamat lokal yang muncul pada terminal, biasanya:

```text
http://localhost:8501
```

---

## 💻 Cara Penggunaan

### Menggunakan Aplikasi Web

1. Buka aplikasi WildlifeVision AI melalui browser.
2. Cari bagian upload gambar.
3. Unggah gambar dengan format JPG, JPEG, atau PNG.
4. Pastikan gambar berhasil ditampilkan pada aplikasi.
5. Klik tombol **Mulai Prediksi**.
6. Tunggu hingga kedua model selesai memproses gambar.
7. Lihat hasil prediksi MobileNetV2.
8. Lihat hasil prediksi Custom CNN.
9. Perhatikan nilai confidence dari masing-masing model.
10. Amati probabilitas prediksi untuk kelima kategori pada setiap model.
11. Bandingkan hasil klasifikasi kedua model.

**Catatan:** Hasil prediksi Custom CNN dan MobileNetV2 dapat berbeda. Perbedaan tersebut merupakan keluaran dari masing-masing model berdasarkan proses pembelajaran dan performa model.

### Contoh Prediksi Menggunakan Python

Contoh berikut menunjukkan cara menggunakan model MobileNetV2 yang telah disimpan untuk melakukan prediksi gambar.

```python
import json
import numpy as np
import tensorflow as tf
from PIL import Image

# Memuat nama kelas
with open("results/reports/class_names.json", "r") as file:
    class_names = json.load(file)

# Memuat model yang telah dilatih
model = tf.keras.models.load_model(
    "models/mobilenetv2/mobilenetv2_model.keras",
    compile=False,
    safe_mode=False,
    custom_objects={
        "preprocess_input": tf.keras.applications.mobilenet_v2.preprocess_input
    }
)

# Memuat gambar
image = Image.open("animal.jpg").convert("RGB")
image = image.resize((160, 160))

# Mengubah gambar menjadi array
image_array = np.asarray(image, dtype=np.float32)

# Menambahkan dimensi batch
image_array = np.expand_dims(image_array, axis=0)

# Melakukan prediksi
predictions = model.predict(image_array, verbose=0)[0]

# Mengambil kelas dengan probabilitas tertinggi
predicted_index = int(np.argmax(predictions))
predicted_class = class_names[predicted_index]
confidence = predictions[predicted_index]

print("Predicted Class:", predicted_class)
print("Confidence:", f"{confidence:.2%}")
```

Jalankan contoh tersebut dari direktori utama proyek dengan menggunakan gambar hewan yang tersedia.

---

## 🌐 Demo Aplikasi

### 🚀 Coba WildlifeVision AI Secara Online

**Demo Publik:** [WildlifeVision AI - Live Demo](https://wildlifevision-ai-hfqsd2hhfwhs6vbrjlde7k.streamlit.app/)

**GitHub Repository:** [WildlifeVision AI - GitHub Repository](https://github.com/whosytasya-star/WildlifeVision-AI)

Aplikasi dikembangkan menggunakan Streamlit dan telah berhasil di-deploy melalui Streamlit Community Cloud sehingga dapat diakses secara publik melalui browser.

Pengguna dapat membuka tautan demo untuk mencoba fitur klasifikasi gambar hewan secara langsung tanpa perlu melakukan instalasi aplikasi di perangkat masing-masing.

Aplikasi menampilkan hasil prediksi dari dua model Deep Learning, yaitu Custom CNN dan MobileNetV2, sehingga pengguna dapat membandingkan hasil klasifikasi pada gambar yang sama.

---

## 📁 Struktur Proyek

Berikut merupakan struktur file utama yang direncanakan untuk diunggah ke repository GitHub. Folder virtual environment, dataset mentah, dan file bobot tambahan tidak disertakan dalam repository.

```text
WildlifeVision-AI/
│
├── .gitignore
│
├── models/
│   ├── custom_cnn/
│   │   └── custom_cnn_model.keras
│   │
│   └── mobilenetv2/
│       └── mobilenetv2_model.keras
│
├── results/
│   ├── plots/
│   │   ├── custom_cnn_accuracy.png
│   │   ├── custom_cnn_loss.png
│   │   ├── custom_cnn_confusion_matrix.png
│   │   ├── mobilenetv2_accuracy.png
│   │   ├── mobilenetv2_loss.png
│   │   └── mobilenetv2_confusion_matrix.png
│   │
│   └── reports/
│       ├── class_names.json
│       ├── custom_cnn_history.json
│       ├── custom_cnn_report.json
│       ├── custom_cnn_report.txt
│       ├── mobilenetv2_history.json
│       ├── mobilenetv2_report.json
│       ├── mobilenetv2_report.txt
│       └── model_comparison.json
│
├── src/
│   ├── check_dataset.py
│   ├── download_data.py
│   ├── evaluate_models.py
│   └── train_models.py
│
├── app.py
├── requirements.txt
└── README.md
```

**Catatan:**

- Folder `data/` tidak disertakan dalam repository karena dataset mentah disimpan terpisah.
- Folder `.venv/` tidak diunggah karena merupakan lingkungan Python lokal.
- File `best_model.weights.h5` tidak diunggah karena model `.keras` sudah disediakan untuk kebutuhan pemuatan model.
- Folder `assets/` dan `outputs/` saat ini belum memiliki file sehingga tidak ditampilkan dalam struktur repository.
- Folder backup eksperimen lokal tidak termasuk dalam struktur repository utama.

---

## 🛠️ Teknologi yang Digunakan

### Bahasa Pemrograman

![Python](https://img.shields.io/badge/Python-3.12.10-3776AB?logo=python&logoColor=white)

### Deep Learning

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16.1-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras&logoColor=white)

### Pengembangan Web

![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?logo=streamlit&logoColor=white)
![CSS](https://img.shields.io/badge/Custom-CSS-1572B6?logo=css3&logoColor=white)

### Pengolahan dan Evaluasi Data

![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Evaluation-F7931E?logo=scikitlearn&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-Image%20Processing-blue)

### Visualisasi Data

- Matplotlib
- Seaborn

### Lingkungan Pengembangan

- Visual Studio Code
- Git
- GitHub
- Python Virtual Environment

---

## 📈 Pengembangan Selanjutnya

### 🔮 Rencana Pengembangan

1. Menambahkan kategori hewan lain agar sistem dapat mengenali lebih banyak jenis hewan.
2. Meningkatkan performa klasifikasi melalui percobaan preprocessing tambahan.
3. Melakukan eksperimen fine-tuning pada model MobileNetV2.
4. Meningkatkan kemampuan aplikasi dalam menangani gambar di luar kategori yang didukung.
5. Menambahkan visualisasi hasil prediksi yang lebih lengkap.
6. Mengoptimalkan model agar proses prediksi menjadi lebih efisien.
7. Menguji model menggunakan gambar dengan latar belakang dan sumber yang lebih beragam.

### 🔬 Pengembangan Eksperimen

- Membandingkan arsitektur CNN pretrained lainnya.
- Menganalisis pengaruh Image Augmentation terhadap hasil klasifikasi.
- Menguji kemampuan model pada gambar dari sumber yang berbeda.
- Mempelajari teknik optimasi model untuk proses deployment.

---

## 📚 Referensi

### Dataset

- Rapidata. *Animals-10 Dataset*. Hugging Face. [Halaman Dataset](https://huggingface.co/datasets/Rapidata/Animals-10)

### Arsitektur Model

- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR. [Research Paper](https://arxiv.org/abs/1801.04381)

### Dokumentasi dan Sumber Pembelajaran

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [NumPy Documentation](https://numpy.org/)

---

## 👩‍💻 Kontributor

### Pengembang Proyek

**Tasya Maharani Savitri**

- Institusi: Universitas Muhammadiyah Malang
- Mata Kuliah: Pembelajaran Mesin
- Proyek: WildlifeVision AI
- Jenis Proyek: Ujian Akhir Praktikum (UAP)

Tanggung jawab pengembangan proyek meliputi pemilihan dataset, preprocessing gambar, pembuatan model Deep Learning, evaluasi model, pengembangan aplikasi Streamlit, serta penyusunan dokumentasi proyek.

---

## 📝 Lisensi

Proyek ini menggunakan dataset Animals-10 yang tersedia melalui Hugging Face.

Dataset dan sumber daya pihak ketiga tetap mengikuti ketentuan lisensi masing-masing. Periksa halaman dataset asli sebelum membagikan ulang gambar yang berasal dari dataset tersebut.

Lisensi kode sumber proyek belum ditentukan. Ketentuan lisensi dapat ditambahkan pada repository apabila proyek akan didistribusikan secara lebih luas.

---

## 🙏 Ucapan Terima Kasih

- Rapidata atas penyediaan dataset Animals-10.
- TensorFlow dan Keras sebagai framework untuk pengembangan Deep Learning.
- Tim pengembang MobileNetV2 atas arsitektur pretrained yang digunakan.
- Streamlit sebagai framework untuk membangun aplikasi web interaktif.
- Universitas Muhammadiyah Malang dan mata kuliah Pembelajaran Mesin.

---

## 📞 Kontak

### Tautan Proyek

- **GitHub Repository:** [WildlifeVision AI - GitHub Repository](https://github.com/whosytasya-star/WildlifeVision-AI)
- **Dataset:** [Animals-10 – Hugging Face](https://huggingface.co/datasets/Rapidata/Animals-10)
- **Live Demo:** [WildlifeVision AI - Live Demo](https://wildlifevision-ai-hfqsd2hhfwhs6vbrjlde7k.streamlit.app/)

---

## 📊 Statistik Proyek

| Metrik | Nilai |
|---|---:|
| Total Gambar Dataset | 5.185 |
| Jumlah Kelas Hewan | 5 |
| Gambar Training | 3.630 |
| Gambar Validation | 775 |
| Gambar Testing | 780 |
| Model yang Dilatih | 2 |
| Akurasi Testing Custom CNN | 32,44% |
| Akurasi Testing MobileNetV2 | **97,69%** |
| Akurasi Validation MobileNetV2 | 98,19% |
| Macro F1-Score MobileNetV2 | 0,98 |
| Model Terpilih | MobileNetV2 |
| Framework Aplikasi Web | Streamlit |

---

<div align="center">

### 🦋 WildlifeVision AI

**Mengenali Jenis Hewan dengan Teknologi Deep Learning**

Dibuat untuk Ujian Akhir Praktikum Pembelajaran Mesin — Universitas Muhammadiyah Malang.

</div>

---

**Terakhir Diperbarui:** Desember 2026
