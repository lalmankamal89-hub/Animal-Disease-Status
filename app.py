import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "animal_disease_model.keras"
LABELS_PATH = BASE_DIR / "models" / "class_names.json"
IMAGE_SIZE = (224, 224)

st.set_page_config(page_title="Animal Disease Image Assistant", page_icon="🐾", layout="wide")
st.title("🐾 Animal Disease Image Assistant")
st.caption("Educational image-classification prototype — not a veterinary diagnosis, forecast, or prescription.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Gemini API key (optional)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="For deployment, prefer Streamlit Secrets: GEMINI_API_KEY = 'your-key'."
    )
    st.divider()
    st.subheader("Model status")
    if MODEL_PATH.is_file() and LABELS_PATH.is_file():
        st.success("Model and labels found")
    else:
        st.warning("Trained model not found")

@st.cache_resource(show_spinner="Loading image model...")
def load_model():
    # Import TensorFlow only when a trained model is available. This lets the
    # Streamlit interface start and explain setup even before training is done.
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with LABELS_PATH.open("r", encoding="utf-8") as f:
        labels = json.load(f)
    if not isinstance(labels, list) or not labels:
        raise ValueError("class_names.json must contain a non-empty JSON list.")
    output_count = int(model.output_shape[-1])
    if output_count != len(labels):
        raise ValueError(
            f"Model has {output_count} outputs but class_names.json has {len(labels)} labels."
        )
    return model, labels

st.info(
    "This application classifies an uploaded image using a model trained on your own labeled dataset. "
    "It does not forecast future outbreaks. A prediction can be wrong and must not guide medication."
)

model = None
class_names = None
if MODEL_PATH.is_file() and LABELS_PATH.is_file():
    try:
        model, class_names = load_model()
    except Exception as exc:
        st.error("The model could not be loaded. Check that the model and label files were generated together.")
        st.exception(exc)
else:
    st.warning(
        "The ZIP does not include a trained model or animal-image dataset. "
        "Add labeled images and run `python train_model.py` before using image predictions."
    )

st.subheader("Upload an animal image")
uploaded_file = st.file_uploader("Choose a JPG, JPEG, PNG, or WEBP image", type=["jpg", "jpeg", "png", "webp"])
animal_type = st.selectbox("Animal type", ["Not specified", "Dog", "Cat", "Cow", "Buffalo", "Goat", "Sheep", "Horse", "Bird", "Other"])
age = st.text_input("Animal age (optional)", placeholder="e.g. 2 years")
symptoms = st.text_area("Observed symptoms (optional)", placeholder="Describe symptoms and how long they have been present.")

if uploaded_file is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        st.image(image, caption="Uploaded image", width=360)
    except Exception as exc:
        st.error(f"Unable to open this image: {exc}")
        st.stop()

    if st.button("Analyze image", type="primary", disabled=(model is None)):
        try:
            resized = image.resize(IMAGE_SIZE)
            batch = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
            with st.spinner("Analyzing image..."):
                scores = np.asarray(model.predict(batch, verbose=0))[0]
            if scores.ndim != 1 or len(scores) != len(class_names):
                raise ValueError("Unexpected model output. Check the model and class_names.json.")
            top_indices = np.argsort(scores)[::-1][:min(3, len(scores))]
            best = int(top_indices[0])
            confidence = float(scores[best]) * 100

            st.subheader("Model result")
            st.metric("Top predicted class", class_names[best], f"{confidence:.1f}% model score")
            st.caption("This score is not a clinically validated probability.")
            for index in top_indices:
                st.write(f"- **{class_names[int(index)]}** — {float(scores[int(index)]) * 100:.1f}%")
            if confidence < 50:
                st.warning("The model score is low. Do not rely on this output; consult a veterinarian.")

            st.subheader("Next steps")
            st.warning(
                "Do not start, stop, or change medicines based on this result. "
                "Only a licensed veterinarian can diagnose the condition and select medication after examination."
            )

            if api_key:
                try:
                    from google import genai
                    prompt = f"""
Provide cautious animal-health education, not a diagnosis or prescription.
The image classifier's unconfirmed label is: {class_names[best]}
Its score is {confidence:.1f}% and is not clinically validated.
Animal: {animal_type}; age: {age or 'not supplied'}.
Reported symptoms: {symptoms or 'not supplied'}.
Explain what the label generally means, other possible explanations, safe non-drug
supportive steps while arranging veterinary advice, urgent warning signs, and what
information to share with a veterinarian. Do not recommend or name medicines,
dosages, antibiotics, antiparasitics, steroids, or human drugs as treatment.
State that a veterinarian must examine the animal and decide treatment.
"""
                    with st.spinner("Preparing general educational information..."):
                        response = genai.Client(api_key=api_key).models.generate_content(
                            model="gemini-2.5-flash", contents=prompt
                        )
                    st.subheader("General educational information")
                    st.markdown(response.text or "No text response was returned.")
                except Exception as exc:
                    st.error(f"Gemini request failed: {exc}")
            else:
                st.caption("Optional: add a Gemini API key to receive general educational information.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.divider()
st.error(
    "Emergency signs such as difficulty breathing, collapse, seizures, severe bleeding, "
    "inability to urinate, or rapid deterioration need immediate veterinary attention."
)
