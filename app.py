
import streamlit as st
import tensorflow as tf
import numpy as np
import json

from PIL import Image, UnidentifiedImageError
from pathlib import Path
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==================================================
# 1. KONFIGURASI DASAR
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "mobilenetv2" / "mobilenetv2_model.keras"
)

CNN_MODEL_PATH = (
    BASE_DIR / "models" / "custom_cnn" / "custom_cnn_model.keras"
)

CLASS_PATH = (
    BASE_DIR / "results" / "reports" / "class_names.json"
)

IMAGE_SIZE = (160, 160)
TEST_ACCURACY = 97.69
CNN_TEST_ACCURACY = 32.44


# ==================================================
# 2. KONFIGURASI HALAMAN
# ==================================================

st.set_page_config(
    page_title="WildlifeVision AI",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 3. CSS TAMPILAN
# ==================================================

st.markdown(
    """
    <style>

    /* BACKGROUND UTAMA */
    .stApp {
        background-color: #F7F5EC;
        color: #294438;
    }

    /* SIDEBAR */
    [data-testid="stSidebar"] {
        background-color: #E8F0E5;
    }

    /* JUDUL */
    .main-title {
        color: #244F3D;
        font-size: 38px;
        font-weight: 800;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #66806D;
        font-size: 16px;
        margin-bottom: 24px;
    }

    .section-title {
        color: #244F3D;
        font-size: 23px;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 15px;
    }

    /* LABEL HASIL */
    .result-label {
        color: #66806D;
        font-size: 13px;
        font-weight: 600;
    }

    .result-value {
        color: #286447;
        font-size: 34px;
        font-weight: 800;
        margin: 8px 0;
    }

    /* LIMA KELAS HEWAN */
    .class-name {
        color: #244F3D;
        font-size: 17px;
        font-weight: 700;
        text-align: center;
    }

    .class-description {
        font-size: 12px;
        color: #829184;
        text-align: center;
    }

    /* FOOTER */
    .footer {
        text-align: center;
        color: #829184;
        font-size: 13px;
        padding: 20px 0;
    }

    /* WARNA TEKS UMUM */
    .stApp,
    .stApp p,
    .stApp label {
        color: #294438;
    }

    /* WARNA JUDUL STREAMLIT */
    h1, h2, h3, h4 {
        color: #244F3D;
    }

    /* KARTU METRIK */
    [data-testid="stMetric"] {
        background-color: #E8F0E5;
    }

    [data-testid="stMetricLabel"] {
        color: #66806D;
    }

    [data-testid="stMetricValue"] {
        color: #244F3D;
    }

    /* TOMBOL UTAMA */
    .stButton > button[kind="primary"] {
        background-color: #244F3D !important;
        color: #FFFFFF !important;
        border-color: #244F3D !important;
    }

    /* MEMASTIKAN TEKS TOMBOL UTAMA TETAP PUTIH */
    .stButton > button[kind="primary"] p,
    .stButton > button[kind="primary"] span,
    .stButton > button[kind="primary"] div {
        color: #FFFFFF !important;
    }

    /* WARNA TOMBOL SAAT DISOROT */
    .stButton > button[kind="primary"]:hover {
        background-color: #386B50 !important;
        color: #FFFFFF !important;
        border-color: #386B50 !important;
    }

    .stButton > button[kind="primary"]:hover p,
    .stButton > button[kind="primary"]:hover span,
    .stButton > button[kind="primary"]:hover div {
        color: #FFFFFF !important;
    }

    /* TOMBOL BIASA */
    .stButton > button:not([kind="primary"]) {
        color: #244F3D;
        border-color: #A8BCA5;
    }

    /* AREA UPLOAD */
    [data-testid="stFileUploader"] {
        background-color: #F0F4EB;
    }

    /* KOTAK INFORMASI */
    [data-testid="stAlert"] {
        color: #294438;
    }

    /* GARIS PEMISAH */
    hr {
        border-color: #D6E3D1;
    }

    /* PROGRESS BAR */
    [data-testid="stProgress"] > div > div > div {
        background-color: #43865C;
    }

    @media (max-width: 640px) {

        .main-title {
            font-size: 27px;
        }

        .subtitle {
            font-size: 13px;
        }

        .result-value {
            font-size: 27px;
        }

    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# 4. MEMUAT MODEL MOBILENETV2
# ==================================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        safe_mode=False,
        custom_objects={
            "preprocess_input": preprocess_input
        }
    )


# ==================================================
# 5. MEMUAT MODEL CUSTOM CNN
# ==================================================

@st.cache_resource
def load_cnn_model():

    return tf.keras.models.load_model(
        CNN_MODEL_PATH,
        compile=False,
        safe_mode=False
    )


# ==================================================
# 6. MEMUAT NAMA KELAS
# ==================================================

@st.cache_data
def load_classes():

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# ==================================================
# 7. VALIDASI FILE
# ==================================================

if not MODEL_PATH.exists():

    st.error(f"File model MobileNetV2 tidak ditemukan: {MODEL_PATH}")
    st.stop()


if not CNN_MODEL_PATH.exists():

    st.error(f"File model Custom CNN tidak ditemukan: {CNN_MODEL_PATH}")
    st.stop()


if not CLASS_PATH.exists():

    st.error(f"File kelas tidak ditemukan: {CLASS_PATH}")
    st.stop()


try:

    model = load_model()
    cnn_model = load_cnn_model()
    class_names = load_classes()

except Exception as error:

    st.error("Model atau data kelas gagal dimuat.")
    st.exception(error)
    st.stop()


if len(class_names) != model.output_shape[-1]:

    st.error("Jumlah kelas tidak sesuai dengan output MobileNetV2.")
    st.stop()


if len(class_names) != cnn_model.output_shape[-1]:

    st.error("Jumlah kelas tidak sesuai dengan output Custom CNN.")
    st.stop()


if len(class_names) != 5:

    st.error("Model harus memiliki lima kelas klasifikasi.")
    st.stop()


# ==================================================
# 8. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🐾 WildlifeVision AI")

    st.caption("Animal Image Classification")

    st.divider()

    st.subheader("Tentang Aplikasi")

    st.write(
        "Aplikasi Deep Learning untuk mengidentifikasi "
        "lima jenis hewan melalui gambar."
    )

    st.divider()

    st.subheader("Informasi Model")

    st.write("**Model 1:** MobileNetV2")
    st.write(f"**Test Accuracy:** {TEST_ACCURACY:.2f}%")

    st.write("**Model 2:** Custom CNN")
    st.write(f"**Test Accuracy:** {CNN_TEST_ACCURACY:.2f}%")

    st.write("**Input:** 160 × 160 piksel")
    st.write("**Jumlah kelas:** 5")


    st.divider()

    st.subheader("Kelas yang Didukung")

    for animal in class_names:
        st.write(f"🐾 {animal}")

    st.divider()

    st.caption("Project Ujian Akhir Pembelajaran Mesin")


# ==================================================
# 9. HEADER UTAMA
# ==================================================

st.markdown(
    '<div class="main-title">🐾 WildlifeVision AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Five Animal Species Classification Using Deep Learning
    </div>
    """,
    unsafe_allow_html=True
)

st.info(
    "Selamat datang di WildlifeVision AI! "
    "Unggah gambar hewan untuk mengetahui hasil prediksi "
    "dari dua model Deep Learning, yaitu MobileNetV2 dan Custom CNN."
)


# ==================================================
# 10. INFORMASI RINGKAS
# ==================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Model Utama",
        value="MobileNetV2"
    )

with col2:
    st.metric(
        label="Jumlah Model",
        value="2 Model"
    )

with col3:
    st.metric(
        label="Jumlah Kelas",
        value="5"
    )


st.divider()


# ==================================================
# 11. AREA KLASIFIKASI
# ==================================================

st.markdown(
    '<div class="section-title">🔍 Klasifikasi Gambar Hewan</div>',
    unsafe_allow_html=True
)

left_col, right_col = st.columns(
    [1, 1],
    gap="large"
)


# ==================================================
# 12. UPLOAD GAMBAR
# ==================================================

with left_col:

    st.subheader("1. Upload Gambar")

    uploaded_file = st.file_uploader(
        "Pilih gambar hewan",
        type=["jpg", "jpeg", "png"],
        help="Format yang didukung: JPG, JPEG, dan PNG."
    )

    st.caption(
        "Gunakan gambar dengan objek hewan yang terlihat jelas."
    )

    image = None

    if uploaded_file is not None:

        try:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Gambar yang diunggah",
                use_container_width=True
            )

        except (UnidentifiedImageError, OSError):

            st.error("File tidak dapat dibaca sebagai gambar.")
            image = None


# ==================================================
# 13. PROSES PREDIKSI DUA MODEL
# ==================================================

with right_col:

    st.subheader("2. Hasil Prediksi")

    if image is None:

        st.info(
            "Unggah gambar terlebih dahulu untuk "
            "memulai proses klasifikasi."
        )

    else:

        predict_button = st.button(
            "🔎 Mulai Prediksi",
            type="primary",
            use_container_width=True
        )

        if predict_button:

            try:

                with st.spinner(
                    "Kedua model sedang menganalisis gambar..."
                ):

                    # Mengubah ukuran gambar
                    resized_image = image.resize(IMAGE_SIZE)

                    # Mengubah gambar menjadi array
                    image_array = np.array(
                        resized_image,
                        dtype=np.float32
                    )

                    # Menambahkan dimensi batch
                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    # ==================================
                    # PREDIKSI MOBILENETV2
                    # ==================================

                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )

                    probabilities = predictions[0]

                    # ==================================
                    # PREDIKSI CUSTOM CNN
                    # ==================================

                    cnn_predictions = cnn_model.predict(
                        image_array,
                        verbose=0
                    )

                    cnn_probabilities = cnn_predictions[0]

                    # Memastikan output kedua model sesuai
                    if (
                        len(probabilities) != len(class_names)
                        or len(cnn_probabilities) != len(class_names)
                    ):

                        raise ValueError(
                            "Output salah satu model tidak sesuai "
                            "dengan jumlah kelas."
                        )

                    # ==================================
                    # HASIL MOBILENETV2
                    # ==================================

                    predicted_index = int(
                        np.argmax(probabilities)
                    )

                    predicted_class = class_names[predicted_index]

                    confidence = float(
                        probabilities[predicted_index] * 100
                    )

                    # ==================================
                    # HASIL CUSTOM CNN
                    # ==================================

                    cnn_predicted_index = int(
                        np.argmax(cnn_probabilities)
                    )

                    cnn_predicted_class = class_names[
                        cnn_predicted_index
                    ]

                    cnn_confidence = float(
                        cnn_probabilities[cnn_predicted_index] * 100
                    )

                # ==================================
                # TAMPILAN HASIL MOBILENETV2
                # ==================================

                st.divider()

                st.markdown(
                    "### 🧠 Hasil Klasifikasi MobileNetV2"
                )

                st.success("Prediksi MobileNetV2 berhasil!")

                with st.container(border=True):

                    st.caption("🐾 HEWAN TERDETEKSI — MOBILENETV2")

                    st.markdown(
                        f'<div class="result-value">{predicted_class}</div>',
                        unsafe_allow_html=True
                    )

                    st.caption(
                        "Model utama berdasarkan hasil evaluasi testing."
                    )

                st.metric(
                    label="Confidence MobileNetV2",
                    value=f"{confidence:.2f}%"
                )

                st.caption(
                    "Confidence merupakan skor keluaran model, "
                    "bukan jaminan bahwa prediksi selalu benar."
                )

                # ==================================
                # PROBABILITAS MOBILENETV2
                # ==================================

                st.markdown(
                    "### 📊 Probabilitas Setiap Kelas — MobileNetV2"
                )

                for index, class_name in enumerate(class_names):

                    probability = float(
                        probabilities[index] * 100
                    )

                    st.write(
                        f"**{class_name} — {probability:.2f}%**"
                    )

                    st.progress(
                        min(
                            max(probability / 100, 0.0),
                            1.0
                        )
                    )

                # ==================================
                # TAMPILAN HASIL CUSTOM CNN
                # ==================================

                st.divider()

                st.markdown(
                    "### 🧠 Hasil Klasifikasi Custom CNN"
                )

                st.success("Prediksi Custom CNN berhasil!")

                with st.container(border=True):

                    st.caption("🐾 HEWAN TERDETEKSI — CUSTOM CNN")

                    st.markdown(
                        f'<div class="result-value">{cnn_predicted_class}</div>',
                        unsafe_allow_html=True
                    )

                    st.caption(
                        "Hasil klasifikasi menggunakan Custom CNN."
                    )

                st.metric(
                    label="Confidence Custom CNN",
                    value=f"{cnn_confidence:.2f}%"
                )

                st.caption(
                    "Confidence merupakan skor keluaran model, "
                    "bukan jaminan bahwa prediksi selalu benar."
                )

                # ==================================
                # PROBABILITAS CUSTOM CNN
                # ==================================

                st.markdown(
                    "### 📊 Probabilitas Setiap Kelas — Custom CNN"
                )

                for index, class_name in enumerate(class_names):

                    probability = float(
                        cnn_probabilities[index] * 100
                    )

                    st.write(
                        f"**{class_name} — {probability:.2f}%**"
                    )

                    st.progress(
                        min(
                            max(probability / 100, 0.0),
                            1.0
                        )
                    )

                # ==================================
                # PERBANDINGAN HASIL PREDIKSI
                # ==================================

                st.divider()

                st.markdown(
                    "### 📋 Perbandingan Hasil Kedua Model"
                )

                comparison_col1, comparison_col2 = st.columns(2)

                with comparison_col1:

                    st.markdown("**MobileNetV2**")

                    st.write(
                        f"Prediksi: **{predicted_class}**"
                    )

                    st.write(
                        f"Confidence: **{confidence:.2f}%**"
                    )

                    st.write(
                        f"Test Accuracy: **{TEST_ACCURACY:.2f}%**"
                    )

                with comparison_col2:

                    st.markdown("**Custom CNN**")

                    st.write(
                        f"Prediksi: **{cnn_predicted_class}**"
                    )

                    st.write(
                        f"Confidence: **{cnn_confidence:.2f}%**"
                    )

                    st.write(
                        f"Test Accuracy: **{CNN_TEST_ACCURACY:.2f}%**"
                    )

                if predicted_class == cnn_predicted_class:

                    st.success(
                        "Kedua model menghasilkan kelas prediksi yang sama."
                    )

                else:

                    st.warning(
                        "Kedua model menghasilkan kelas prediksi yang berbeda."
                    )

            except Exception as error:

                st.error("Terjadi kesalahan saat prediksi.")
                st.exception(error)


# ==================================================
# 14. LIMA KELAS HEWAN
# ==================================================

st.divider()

st.markdown(
    '<div class="section-title">🐾 Lima Kelas Hewan</div>',
    unsafe_allow_html=True
)

class_columns = st.columns(5)

for index, animal in enumerate(class_names):

    with class_columns[index]:

        with st.container(border=True):

            st.markdown(
                f'<div class="class-name">🐾 {animal}</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <div class="class-description">
                    Kelas klasifikasi model
                </div>
                """,
                unsafe_allow_html=True
            )


# ==================================================
# 15. PETUNJUK PENGGUNAAN
# ==================================================

st.divider()

with st.expander("📖 Cara Menggunakan Aplikasi"):

    st.markdown(
        """
        **Langkah-langkah penggunaan:**

        1. Klik tombol upload gambar.
        2. Pilih gambar hewan dengan format JPG, JPEG, atau PNG.
        3. Pastikan gambar berhasil ditampilkan.
        4. Klik tombol **Mulai Prediksi**.
        5. Tunggu kedua model memproses gambar.
        6. Periksa hasil prediksi MobileNetV2 dan Custom CNN.
        7. Bandingkan nilai confidence dari kedua model.
        8. Amati probabilitas dari seluruh kelas pada masing-masing model.
        """
    )


# ==================================================
# 16. BATASAN PREDIKSI
# ==================================================

with st.expander("⚠️ Batasan Penggunaan Model"):

    st.warning(
        "Model hanya dilatih untuk lima kelas: "
        "Butterfly, Cat, Dog, Elephant, dan Horse."
    )

    st.write(
        "Jika gambar berasal dari jenis hewan lain atau "
        "objek selain hewan, model tetap dapat memberikan "
        "prediksi salah satu dari lima kelas tersebut. "
        "Oleh karena itu, hasil pada gambar di luar kelas "
        "target tidak dapat dianggap sebagai identifikasi valid."
    )

    st.write(
        "Kualitas gambar, pencahayaan, sudut pengambilan, "
        "dan kemiripan objek dapat memengaruhi hasil prediksi."
    )


# ==================================================
# 17. INFORMASI PROJECT
# ==================================================

with st.expander("ℹ️ Tentang WildlifeVision AI"):

    st.write(
        """
        WildlifeVision AI merupakan project klasifikasi gambar
        berbasis Deep Learning dalam kegiatan Ujian Akhir
        Pembelajaran Mesin.

        Project ini membandingkan dua arsitektur Deep Learning,
        yaitu Custom CNN dan MobileNetV2.

        MobileNetV2 dipilih sebagai model utama aplikasi
        berdasarkan hasil evaluasi pada data testing.
        """
    )

    st.write("**Model 1:** MobileNetV2")
    st.write(f"**Test Accuracy MobileNetV2:** {TEST_ACCURACY:.2f}%")

    st.write("**Model 2:** Custom CNN")
    st.write(f"**Test Accuracy Custom CNN:** {CNN_TEST_ACCURACY:.2f}%")

    st.write("**Ukuran input:** 160 × 160 piksel")
    st.write("**Jumlah kelas:** 5")



# ==================================================
# 18. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        🐾 WildlifeVision AI<br>
        Tasya Maharani Savitri<br>
        Image Classification Using Deep Learning
    </div>
    """,
    unsafe_allow_html=True
)
