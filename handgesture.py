import cv2
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

DATASET_PATH = "dataset4/test/test"
MODEL_FILE = "gesture_image_model.pkl"

def extract_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 60, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)
    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments)

    for i in range(len(hu)):
        hu[i] = -np.sign(hu[i]) * np.log10(abs(hu[i]) + 1e-10)

    return hu.flatten()

def load_dataset():
    data = []
    labels = []

    for label in os.listdir(DATASET_PATH):
        folder = os.path.join(DATASET_PATH, label)
        if not os.path.isdir(folder):
            continue

        for file in os.listdir(folder):
            path = os.path.join(folder, file)
            img = cv2.imread(path)

            if img is None:
                continue

            features = extract_features(img)

            if features is not None:
                data.append(features)
                labels.append(label)

    return np.array(data), np.array(labels)

def train_model():
    print("Loading dataset...")
    X, y = load_dataset()

    if len(X) == 0:
        print("No images found.")
        return

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", round(acc * 100, 2), "%")

    # Save model
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)

    print("Model saved.")

    # ===== Graph 1: Class Distribution =====
    unique, counts = np.unique(y, return_counts=True)

    plt.figure()
    plt.bar(unique, counts)
    plt.title("Class Distribution")
    plt.xlabel("Gesture")
    plt.ylabel("Number of Images")
    plt.show()

    # ===== Graph 2: Confusion Matrix =====
    cm = confusion_matrix(y_test, y_pred, labels=unique)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=unique,
                yticklabels=unique)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

def predict_image(image_path):

    if not os.path.exists(MODEL_FILE):
        print("Train model first.")
        return

    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)

    img = cv2.imread(image_path)

    if img is None:
        print("Image not found.")
        return

    features = extract_features(img)

    if features is None:
        print("No hand detected.")
        return

    prediction = model.predict([features])[0]
    print("Prediction:", prediction)

    display_img = img.copy()
    cv2.putText(display_img,
                f"Prediction: {prediction}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2)

    cv2.imshow("Gesture Prediction", display_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":

    print("\n1 - Train Model (with Graphs)")
    print("2 - Test Image")
    print("3 - Exit")

    choice = input("Enter choice: ")

    if choice == "1":
        train_model()

    elif choice == "2":
        path = input("Enter image path: ")
        predict_image(path)

    else:
        print("Exiting...")