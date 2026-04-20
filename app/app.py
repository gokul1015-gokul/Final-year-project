import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load trained model
MODEL_PATH = "../model/skin_disease_cnn_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Class labels (HAM10000)
CLASS_NAMES = [
    "Actinic keratoses",
    "Basal cell carcinoma",
    "Benign keratosis-like lesions",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic nevi",
    "Vascular lesions"
]

# Offline AI explanation & treatment
def get_ai_explanation(disease):
    explanations = {
        "Actinic keratoses": (
            "Actinic keratosis is caused by long-term sun exposure.\n\n"
            "• Symptoms: Rough, scaly patches on skin\n"
            "• Treatment: Sun protection, topical creams, cryotherapy\n"
            "• Advice: Consult a dermatologist for early treatment"
        ),

        "Basal cell carcinoma": (
            "Basal cell carcinoma is a common and slow-growing skin cancer.\n\n"
            "• Symptoms: Shiny bump or non-healing sore\n"
            "• Treatment: Minor surgery or topical medication\n"
            "• Advice: Early detection ensures excellent recovery"
        ),

        "Benign keratosis-like lesions": (
            "These are non-cancerous skin growths.\n\n"
            "• Symptoms: Wart-like or scaly appearance\n"
            "• Treatment: Usually not required\n"
            "• Advice: Medical removal only if irritation occurs"
        ),

        "Dermatofibroma": (
            "Dermatofibroma is a harmless skin nodule.\n\n"
            "• Symptoms: Firm small bump\n"
            "• Treatment: Not required unless cosmetic removal\n"
            "• Advice: Generally safe and non-cancerous"
        ),

        "Melanoma": (
            "Melanoma is a serious and aggressive skin cancer.\n\n"
            "• Symptoms: Change in mole size, color, or shape\n"
            "• Treatment: Surgery, immunotherapy, chemotherapy\n"
            "• Advice: Immediate medical consultation is essential"
        ),

        "Melanocytic nevi": (
            "Melanocytic nevi are common moles.\n\n"
            "• Symptoms: Brown or black spots\n"
            "• Treatment: Usually none\n"
            "• Advice: Monitor for sudden changes"
        ),

        "Vascular lesions": (
            "Vascular lesions are caused by abnormal blood vessels.\n\n"
            "• Symptoms: Red or purple skin marks\n"
            "• Treatment: Laser therapy or observation\n"
            "• Advice: Consult doctor if bleeding occurs"
        )
    }

    return explanations.get(disease, "No information available.")

# Image preprocessing
def preprocess_image(image):
    image = image.resize((28, 28))
    image = np.array(image) / 255.0
    image = image.reshape(1, 28, 28, 3)
    return image

# Streamlit UI
st.set_page_config(page_title="AI Skin Disease Diagnosis", layout="centered")

st.title("🩺 AI-Based Skin Disease Diagnosis")
st.markdown("Upload a skin image to detect the disease using AI.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Diagnose"):
        processed_image = preprocess_image(image)
        prediction = model.predict(processed_image)

        predicted_class = CLASS_NAMES[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        st.subheader("🧾 Diagnosis Result")
        st.write(f"**Detected Disease:** {predicted_class}")
        st.write(f"**Confidence:** {confidence:.2f}%")

        st.subheader("🤖 AI Explanation & Sample Treatment")
        st.write(get_ai_explanation(predicted_class))

       ''' st.warning(
            "⚠️ Disclaimer: This system is for educational purposes only. "
            "Please consult a certified dermatologist for medical advice."
        )'''
