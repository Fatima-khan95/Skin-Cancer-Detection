import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import kagglehub

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix
)

# Load saved models
rf_model = joblib.load("random_forest_model.pkl")
cnn_model = tf.keras.models.load_model("cnn_model.keras")

# Load Random Forest validation data
X_val = np.load("X_val.npy")
y_val = np.load("y_val.npy")

X_val = X_val.reshape(len(X_val), -1)

rf_prob = rf_model.predict_proba(X_val)[:, 1]

# Load dataset location
path = kagglehub.dataset_download(
    "nischaydnk/isic-2020-jpg-224x224-resized"
)

image_folder = os.path.join(path, "train-image")

image_paths = {}

for root, dirs, files in os.walk(image_folder):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            image_id = os.path.splitext(file)[0]
            image_paths[image_id] = os.path.join(root, file)

# Load CNN validation data
val = pd.read_csv("validation.csv")

val["filepath"] = val["isic_id"].map(image_paths)
val["target"] = val["target"].astype(str)

datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

generator = datagen.flow_from_dataframe(
    val,
    x_col="filepath",
    y_col="target",
    classes=["0", "1"],
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False
)

print("\nGenerating CNN Predictions...")

cnn_prob = cnn_model.predict(generator).flatten()
cnn_labels = generator.classes


# Find best prediction threshold
def optimize_threshold(name, labels, probabilities):

    best_f1 = -1
    best_threshold = 0.5

    for threshold in np.arange(0.05, 1.0, 0.01):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            labels,
            predictions,
            zero_division=0
        )

        if score > best_f1:
            best_f1 = score
            best_threshold = threshold

    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    print("\n", name)
    print("-----------------------------")

    print("Best Threshold:",
          round(best_threshold, 2))

    print("Accuracy:",
          round(accuracy_score(
              labels, predictions
          ) * 100, 2), "%")

    print("Precision:",
          round(precision_score(
              labels, predictions,
              zero_division=0
          ) * 100, 2), "%")

    print("Recall:",
          round(recall_score(
              labels, predictions,
              zero_division=0
          ) * 100, 2), "%")

    print("F1 Score:",
          round(best_f1, 4))

    print("Balanced Accuracy:",
          round(balanced_accuracy_score(
              labels, predictions
          ) * 100, 2), "%")

    print("Confusion Matrix:")
    print(confusion_matrix(labels, predictions))

    return float(best_threshold)


# Optimize both models
rf_threshold = optimize_threshold(
    "Optimized Random Forest",
    y_val,
    rf_prob
)

cnn_threshold = optimize_threshold(
    "Optimized CNN",
    cnn_labels,
    cnn_prob
)

# Save selected thresholds
thresholds = {
    "random_forest": rf_threshold,
    "cnn": cnn_threshold
}

joblib.dump(thresholds, "model_thresholds.pkl")

print("\nModel optimization completed!")