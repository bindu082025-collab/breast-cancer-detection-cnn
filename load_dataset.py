import os
import cv2 
import numpy as np


def load_data():

    dataset_path = r"C:\Users\bindu\OneDrive\Documents\IDC\archive"

    X = []
    y = []

    for patient in os.listdir(dataset_path):

        patient_path = os.path.join(dataset_path, patient)

        if not os.path.isdir(patient_path):
            continue

        for label in ["0", "1"]:

            class_path = os.path.join(patient_path, label)

            if not os.path.exists(class_path):
                continue

            for image_name in os.listdir(class_path):

                image_path = os.path.join(class_path, image_name)

                img = cv2.imread(image_path)

                if img is not None:

                    # Resize all images to same size
                    img = cv2.resize(img, (50, 50))

                    X.append(img)
                    y.append(int(label))

    X = np.array(X)
    y = np.array(y)

    return X, y


# Run only when this file is executed directly
if __name__ == "__main__":

    X, y = load_data()

    print("Images Loaded:", len(X))
    print("Labels Loaded:", len(y))

    print("X Shape:", X.shape)
    print("y Shape:", y.shape)