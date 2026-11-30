import os
import pandas as pd
import tensorflow as tf
import kagglehub
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score
)

tf.keras.utils.set_random_seed(42)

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

# Load CSV files
train = pd.read_csv("train.csv")
val = pd.read_csv("validation.csv")

train["filepath"] = train["isic_id"].map(image_paths)
val["filepath"] = val["isic_id"].map(image_paths)

train["target"] = train["target"].astype(str)
val["target"] = val["target"].astype(str)

# Training image augmentation
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.15,
    horizontal_flip=True,
    vertical_flip=True
)

# Validation preprocessing
val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_generator = train_datagen.flow_from_dataframe(
    train,
    x_col="filepath",
    y_col="target",
    classes=["0", "1"],
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=True,
    seed=42
)

val_generator = val_datagen.flow_from_dataframe(
    val,
    x_col="filepath",
    y_col="target",
    classes=["0", "1"],
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False
)

# Load pre-trained MobileNetV2
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# Create CNN model
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)

output = Dense(1, activation="sigmoid")(x)

model = Model(
    inputs=base_model.input,
    outputs=output
)

# Compile model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

# Display model structure
model.summary()

# Train CNN
print("\nTraining CNN Model...")

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10
)

# Save trained model
model.save("cnn_model.keras")

print("\nCNN Model saved successfully!")

# Make predictions
val_generator.reset()

y_prob = model.predict(val_generator).flatten()
y_pred = (y_prob >= 0.5).astype(int)

y_true = val_generator.classes

# Evaluation
print("\nCNN Model Results")

print("Accuracy:",
      accuracy_score(y_true, y_pred) * 100)

print("Balanced Accuracy:",
      balanced_accuracy_score(y_true, y_pred) * 100)

print("ROC-AUC:",
      roc_auc_score(y_true, y_prob))

print("\nClassification Report:")

print(classification_report(
    y_true,
    y_pred,
    target_names=["Benign", "Malignant"],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.savefig("cnn_confusion_matrix.png")
plt.close()

# Accuracy graph
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"],
         label="Training Accuracy")

plt.plot(history.history["val_accuracy"],
         label="Validation Accuracy")

plt.title("CNN Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("cnn_accuracy.png")
plt.close()

# Loss graph
plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"],
         label="Training Loss")

plt.plot(history.history["val_loss"],
         label="Validation Loss")

plt.title("CNN Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.savefig("cnn_loss.png")
plt.close()

print("\nCNN Training and Evaluation Completed!")