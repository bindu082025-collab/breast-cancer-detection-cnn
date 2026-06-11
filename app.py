import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load trained model
model = load_model("idc_cnn_model.keras")

# Title
st.title("🩺 Invasive Ductal Carcinoma (IDC) Detection System")
st.write("Deep Learning Based IDC Detection using CNN")

# Upload image
uploaded_file = st.file_uploader(
    "Upload Histopathology Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    # Display uploaded image
    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image",
        width=350
    )

    # Reset file pointer
    uploaded_file.seek(0)

    # Read image using OpenCV
    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    # Preprocessing
    img = cv2.resize(img, (50, 50))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediction
    prediction = model.predict(
        img,
        verbose=0
    )[0][0]

    # Show raw value
    st.subheader("Prediction Result")
    st.write("Raw Prediction Value:", round(float(prediction), 4))

    # Classification
    if prediction > 0.5:

        confidence = prediction * 100

        st.error("🔴 IDC Detected")
        st.write(f"Confidence: {confidence:.2f}%")
        st.progress(int(confidence))

    else:

        confidence = (1 - prediction) * 100

        st.success("🟢 Non-IDC Detected")
        st.write(f"Confidence: {confidence:.2f}%")
        st.progress(int(confidence))