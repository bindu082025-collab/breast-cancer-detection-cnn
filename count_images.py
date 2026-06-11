import os
dataset_path = r"C:\Users\bindu\OneDrive\Documents\HOLIDAYS\IDC\archive"
count_0 = 0
count_1 = 0
for patient in os.listdir(dataset_path):
    patient_path = os.path.join(dataset_path, patient)
    if not os.path.isdir(patient_path):
        continue
    class0 = os.path.join(patient_path, "0")
    class1 = os.path.join(patient_path, "1")
    if os.path.exists(class0):
        count_0 += len(os.listdir(class0))
    if os.path.exists(class1):
        count_1 += len(os.listdir(class1))
print("\nDataset Summary")
print("-" * 30)
print("Non-IDC Images (0):", count_0)
print("IDC Images (1):", count_1)
print("Total Images:", count_0 + count_1)