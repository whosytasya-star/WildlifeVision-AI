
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

CLASS_PATH = (
    BASE_DIR / "results" / "reports" / "class_names.json"
)

IMAGE_SIZE = (160, 160)
TEST_ACCURACY = 97.69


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
# 4. MEMUAT MODEL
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
# 5. MEMUAT NAMA KELAS
# ==================================================

@st.cache_data
def load_classes():

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# ==================================================
# 6. VALIDASI FILE
# ==================================================

if not MODEL_PATH.exists():

    st.error(f"File model tidak ditemukan: {MODEL_PATH}")
    st.stop()


if not CLASS_PATH.exists():

    st.error(f"File kelas tidak ditemukan: {CLASS_PATH}")
    st.stop()


try:

    model = load_model()
    class_names = load_classes()

except Exception as error:

    st.error("Model atau data kelas gagal dimuat.")
    st.exception(error)
    st.stop()


if len(class_names) != model.output_shape[-1]:

    st.error("Jumlah kelas tidak sesuai dengan output model.")
    st.stop()


if len(class_names) != 5:

    st.error("Model harus memiliki lima kelas klasifikasi.")
    st.stop()


# ==================================================
# 7. SIDEBAR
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

    st.write("**Model:** MobileNetV2")
    st.write("**Input:** 160 × 160 piksel")
    st.write("**Jumlah kelas:** 5")
    st.write(f"**Test Accuracy:** {TEST_ACCURACY:.2f}%")

    st.divider()

    st.subheader("Kelas yang Didukung")

    for animal in class_names:
        st.write(f"🐾 {animal}")

    st.divider()

    st.caption("Project Ujian Akhir Pembelajaran Mesin")


# ==================================================
# 8. HEADER UTAMA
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
    "Unggah gambar hewan untuk mengetahui kelas "
    "yang diprediksi oleh model MobileNetV2."
)


# ==================================================
# 9. INFORMASI RINGKAS
# ==================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Model Utama",
        value="MobileNetV2"
    )

with col2:
    st.metric(
        label="Jumlah Kelas",
        value="5"
    )

with col3:
    st.metric(
        label="Test Accuracy",
        value=f"{TEST_ACCURACY:.2f}%"
    )


st.divider()


# ==================================================
# 10. AREA KLASIFIKASI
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
# 11. UPLOAD GAMBAR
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
# 12. PROSES PREDIKSI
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
                    "Model sedang menganalisis gambar..."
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

                    # Prediksi menggunakan model
                    # Preprocessing sudah terdapat di dalam model
                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )

                    probabilities = predictions[0]

                    if len(probabilities) != len(class_names):
                        raise ValueError(
                            "Output model tidak sesuai jumlah kelas."
                        )

                    # Menentukan kelas prediksi
                    predicted_index = int(
                        np.argmax(probabilities)
                    )

                    predicted_class = class_names[predicted_index]

                    confidence = float(
                        probabilities[predicted_index] * 100
                    )

                # ----------------------------------
                # HASIL PREDIKSI
                # ----------------------------------

                st.success("Analisis gambar berhasil!")

                with st.container(border=True):

                    st.caption("🐾 HEWAN TERDETEKSI")

                    st.markdown(
                        f'<div class="result-value">{predicted_class}</div>',
                        unsafe_allow_html=True
                    )

                    st.caption(
                        "Hasil klasifikasi menggunakan MobileNetV2"
                    )

                st.metric(
                    label="Confidence",
                    value=f"{confidence:.2f}%"
                )

                st.caption(
                    "Confidence merupakan skor keluaran model, "
                    "bukan jaminan bahwa prediksi selalu benar."
                )

                # ----------------------------------
                # PROBABILITAS SETIAP KELAS
                # ----------------------------------

                st.markdown(
                    "### 📊 Probabilitas Setiap Kelas"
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

            except Exception as error:

                st.error("Terjadi kesalahan saat prediksi.")
                st.exception(error)


# ==================================================
# 13. LIMA KELAS HEWAN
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
# 14. PETUNJUK PENGGUNAAN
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
        5. Tunggu model memproses gambar.
        6. Periksa kelas prediksi dan nilai confidence.
        7. Amati probabilitas dari seluruh kelas.
        """
    )


# ==================================================
# 15. BATASAN PREDIKSI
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
# 16. INFORMASI PROJECT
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

    st.write("**Model utama:** MobileNetV2")
    st.write("**Ukuran input:** 160 × 160 piksel")
    st.write("**Jumlah kelas:** 5")
    st.write(f"**Test Accuracy:** {TEST_ACCURACY:.2f}%")


# ==================================================
# 17. FOOTER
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
