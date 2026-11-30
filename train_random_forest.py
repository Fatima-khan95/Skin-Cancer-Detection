import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    roc_auc_score
)

# Load preprocessed data
X_train = np.load("X_train.npy")
y_train = np.load("y_train.npy")

X_val = np.load("X_val.npy")
y_val = np.load("y_val.npy")

# Convert images into 1D arrays
X_train = X_train.reshape(len(X_train), -1)
X_val = X_val.reshape(len(X_val), -1)

print("Training data shape:", X_train.shape)
print("Validation data shape:", X_val.shape)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the model
print("\nTraining Random Forest Model...")

start = time.time()

model.fit(X_train, y_train)

end = time.time()

print("Training completed successfully!")
print("Training time:", round(end - start, 2), "seconds")

# Make predictions
y_pred = model.predict(X_val)
y_prob = model.predict_proba(X_val)[:, 1]

# Calculate accuracy
accuracy = accuracy_score(y_val, y_pred)

print("\nRandom Forest Results")
print("-----------------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("Balanced Accuracy:",
      round(balanced_accuracy_score(y_val, y_pred) * 100, 2), "%")

print("ROC-AUC:", round(roc_auc_score(y_val, y_prob), 4))

# Classification report
print("\nClassification Report:")

print(classification_report(
    y_val,
    y_pred,
    target_names=["Benign", "Malignant"],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_val, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Save trained model
joblib.dump(model, "random_forest_model.pkl")

print("\nModel saved successfully!")

# Display confusion matrix graph
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.savefig("random_forest_confusion_matrix.png")
plt.show()