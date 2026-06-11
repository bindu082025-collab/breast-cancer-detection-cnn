# Deep Learning Based Breast Cancer Detection Using CNN

## Overview

This project implements a Convolutional Neural Network (CNN) to detect Invasive Ductal Carcinoma (IDC) from breast histopathology image patches.

The model is trained on histopathological breast tissue images and classifies images into:

* IDC (Cancerous)
* Non-IDC (Non-Cancerous)

A Streamlit web application is also developed to allow users to upload images and obtain predictions.

## Features

* Image preprocessing and normalization
* Custom CNN architecture
* Binary classification using Deep Learning
* Model evaluation using:

  * Accuracy
  * Precision
  * Recall
  * F1-Score
  * Confusion Matrix
* External image testing
* Streamlit-based graphical user interface

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* OpenCV
* Scikit-Learn
* Streamlit
* Pillow

## CNN Architecture

* Conv2D (32 Filters)
* MaxPooling2D
* Conv2D (64 Filters)
* MaxPooling2D
* Flatten Layer
* Dense Layer (128 Neurons)
* Output Layer (1 Neuron, Sigmoid Activation)

## Project Structure

```text
IDC/
│
├── load_dataset.py
├── preprocess.py
├── train_model.py
├── evaluate_model.py
├── predict.py
├── app.py
├── idc_cnn_model.keras
├── requirements.txt
└── README.md
```

## Performance

* Accuracy: ~83%
* Recall: ~89%
* F1 Score: ~0.70

## Running the Project

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Streamlit Application

```bash
streamlit run app.py
```

## Author

Bindu
