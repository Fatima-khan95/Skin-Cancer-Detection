
import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import kagglehub
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Load trained models
rf_model = joblib.load("random_forest_model.pkl")
cnn_model = tf.keras.models.load_model("cnn_model.keras")

# Load optimized thresholds
thresholds = joblib.load("model_thresholds.pkl")

# Random Forest testing data
X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")

X_test = X_test.reshape(len(X_test), -1)

print("Testing Random Forest...")

rf_prob = rf_model.predict_proba(X_test)[:, 1]

# Dataset location
path = kagglehub.dataset_download(
    "nischaydnk/isic-2020-jpg-224x224-resized"
)

image_folder = os.path.join(path, "train-image")

# Find image paths
image_paths = {}

for root, dirs, files in os.walk(image_folder):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            image_id = os.path.splitext(file)[0]
            image_paths[image_id] = os.path.join(root, file)

# Load CNN testing data
test = pd.read_csv("test.csv")

test["filepath"] = test["isic_id"].map(image_paths)
test["target"] = test["target"].astype(str)

datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

generator = datagen.flow_from_dataframe(
    test,
    x_col="filepath",
    y_col="target",
    classes=["0", "1"],
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False
)

print("\nTesting CNN Model...")

cnn_prob = cnn_model.predict(generator).flatten()
cnn_labels = generator.classes


# Model evaluation function
def evaluate_model(name, labels, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(
        labels, predictions, zero_division=0
    )
    recall = recall_score(
        labels, predictions, zero_division=0
    )
    f1 = f1_score(
        labels, predictions, zero_division=0
    )
    balanced = balanced_accuracy_score(
        labels, predictions
    )
    auc = roc_auc_score(labels, probabilities)

    print("\n", name)
    print("--------------------------------")

    print("Threshold:", round(threshold, 2))
    print("Test Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1, 4))
    print("Balanced Accuracy:", round(balanced * 100, 2), "%")
    print("ROC-AUC:", round(auc, 4))

    print("\nClassification Report:")

    print(classification_report(
        labels,
        predictions,
        target_names=["Benign", "Malignant"],
        zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(labels, predictions)

    print("Confusion Matrix:")
    print(cm)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign", "Malignant"],
        yticklabels=["Benign", "Malignant"]
    )

    plt.title(name + " - Test Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()
    plt.savefig(name.replace(" ", "_") + "_test.png")
    plt.close()

    return {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1,
        "Balanced Accuracy": balanced * 100,
        "ROC-AUC": auc
    }


# Evaluate Random Forest
rf_result = evaluate_model(
    "Random Forest",
    y_test,
    rf_prob,
    thresholds["random_forest"]
)

# Evaluate CNN
cnn_result = evaluate_model(
    "CNN MobileNetV2",
    cnn_labels,
    cnn_prob,
    thresholds["cnn"]
)

# Save final comparison
results = pd.DataFrame([rf_result, cnn_result])

results.to_csv(
    "final_model_comparison.csv",
    index=False
)

print("\nFinal Model Comparison:")
print(results.to_string(index=False))

# Comparison graph
results.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "Balanced Accuracy"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Final Model Performance Comparison")
plt.ylabel("Percentage")
plt.xticks(rotation=0)
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig("final_model_comparison.png")
plt.close()

print("\nFinal Testing Completed Successfully!")
