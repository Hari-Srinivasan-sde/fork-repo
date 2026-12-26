"""Streamlit plant-leaf disease classifier backed by a pretrained Hugging Face model."""
from __future__ import annotations

from typing import Any

import streamlit as st
from PIL import Image, ImageOps

MODEL_ID = "Kathir56/plant-disease-tamilnadu"

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="wide")
st.title("🌿 Plant Disease Detection")
st.write(
    "Upload a clear photo of one plant leaf. A pretrained image-classification model "
    "will return the most likely PlantVillage category and its confidence score."
)
st.info(
    "Educational screening tool only. It may be wrong, especially on field photos or "
    "crops outside its training classes. Do not use a prediction alone to choose a "
    "treatment; confirm concerns with a qualified agricultural expert."
)

@st.cache_resource(show_spinner="Loading the pretrained plant model (first run only)...")
def load_classifier() -> Any:
    from transformers import pipeline
    return pipeline("image-classification", model=MODEL_ID, device=-1)

uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png", "webp"])
if uploaded is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        preview, output = st.columns([1, 1])
        with preview:
            st.image(image, caption="Uploaded leaf image", use_container_width=True)
        with st.spinner("Analyzing the image..."):
            classifier = load_classifier()
            predictions = classifier(image, top_k=5)
        with output:
            st.subheader("Model results")
            if not predictions:
                st.warning("No prediction was returned. Try another clear leaf image.")
            else:
                best = predictions[0]
                confidence = float(best["score"])
                label = str(best["label"])
                st.metric(
                    "Top prediction",
                    label.replace("___", " — ").replace("_", " "),
                    f"{confidence:.1%} confidence",
                )
                if confidence < 0.55:
                    st.warning(
                        "The model is uncertain. Retake the photo in good daylight "
                        "with one leaf clearly visible."
                    )
                st.markdown("**Top 5 model predictions**")
                for item in predictions:
                    name = str(item["label"]).replace("___", " — ").replace("_", " ")
                    score = float(item["score"])
                    st.write(f"{name}: {score:.1%}")
                    st.progress(score)
        if "healthy" in str(predictions[0]["label"]).lower():
            st.success(
                "The model's top category is labelled healthy. "
                "This does not guarantee the plant is disease-free."
            )
        st.caption(
            "Model confidence is not the same as a confirmed diagnosis. "
            "Photo conditions and real-world crop variation affect results."
        )
    except Exception as exc:
        st.error(f"Could not analyze this image: {exc}")
        st.caption(
            "Check your internet connection for the first model download, "
            "then retry with a JPG or PNG photo."
        )

with st.expander("About this project"):
    st.write(
        "This project uses a pretrained MobileNetV2 image classifier hosted on Hugging Face. "
        "Its model card lists 38 PlantVillage categories, including several common crops "
        "grown in India. The model is not a replacement for field inspection or expert advice."
    )
    st.markdown(f"Model: [{MODEL_ID}](https://huggingface.co/{MODEL_ID})")
