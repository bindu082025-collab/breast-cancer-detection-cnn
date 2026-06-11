import cv2
import numpy as np

from tensorflow.keras.models import load_model


# Load Saved Model
model = load_model("idc_cnn_model.keras")


# Path of Image to Predict
image_path = r"C:\Users\bindu\OneDrive\Documents\IDC\sampleimages\10279_idx5_x151_y1151_class1.png"
# Read Image
img = cv2.imread(image_path)

# Resize to training size
img = cv2.resize(img, (50, 50))

# Normalize
img = img / 255.0

# Add Batch Dimension
img = np.expand_dims(img, axis=0)

# Predict
prediction = model.predict(img)

pred = prediction[0][0]

if pred > 0.5:
    print("Prediction: IDC")
    print("Confidence:", round(pred * 100, 2), "%")
else:
    print("Prediction: Non-IDC")
    print("Confidence:", round((1 - pred) * 100, 2), "%")


