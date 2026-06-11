from load_dataset import load_data
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

from tensorflow.keras.models import load_model
import numpy as np

# Load Dataset
X, y = load_data()

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Normalization
X_test = X_test / 255.0

# Load Saved Model
model = load_model("idc_cnn_model.keras")

# Predictions
y_pred = model.predict(X_test)

# Convert probabilities into 0 and 1
y_pred = (y_pred > 0.5).astype(int)

# Evaluation Metrics
cm = confusion_matrix(y_test, y_pred)

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

print("\nPrecision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))