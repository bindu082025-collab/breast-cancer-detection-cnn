from load_dataset import load_data
from sklearn.model_selection import train_test_split

X, y = load_data()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# Normalization
X_train = X_train / 255.0
X_test = X_test / 255.0
print("Normalization Completed")
print("X_train Shape:", X_train.shape)
print("X_test Shape:", X_test.shape)

print("y_train Shape:", y_train.shape)
print("y_test Shape:", y_test.shape)