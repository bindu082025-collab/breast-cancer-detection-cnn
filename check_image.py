import cv2
import os

image_path = r"archive\10253\0"

first_image = os.listdir(image_path)[0]

full_path = os.path.join(image_path, first_image)

img = cv2.imread(full_path)

print("File Name:", first_image)
print("Shape:", img.shape)
print("Data Type:", img.dtype)