import numpy as np
import streamlit as st
from PIL import Image
import cv2
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

# Page config
st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️")

st.title("✍️ Handwritten Digit Recognition")
st.write("Draw a digit between 0 and 9 and click Predict.")

# Load trained model
@st.cache_resource
def load_digit_model():
    return load_model("model/digit_model.h5")

model = load_digit_model()

# Canvas for drawing
canvas_result = st_canvas(
    fill_color="black",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

def preprocess_image(img_array):
    # Convert RGBA to grayscale
    gray = cv2.cvtColor(img_array.astype("uint8"), cv2.COLOR_RGBA2GRAY)

    # Resize to 28x28
    resized = cv2.resize(gray, (28, 28))

    # Invert colors: black background, white digit -> MNIST style
    inverted = 255 - resized

    # Normalize
    normalized = inverted.astype("float32") / 255.0

    # Reshape for model
    final_img = normalized.reshape(1, 28, 28, 1)
    return final_img, normalized

if st.button("Predict"):
    if canvas_result.image_data is not None:
        img = canvas_result.image_data
        processed_img, preview_img = preprocess_image(img)

        prediction = model.predict(processed_img)
        predicted_digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction)) * 100

        st.subheader(f"Prediction: {predicted_digit}")
        st.write(f"Confidence: {confidence:.2f}%")

        st.image(preview_img, caption="Processed 28x28 Image", width=150, clamp=True)
    else:
        st.warning("Please draw a digit first.")