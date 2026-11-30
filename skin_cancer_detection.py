# ============================================
# TASK 1: Dataset Preparation (UPDATED)
# Includes: Preprocessing, Resizing, Encoding, and Splitting
# ============================================

import os
import cv2
import numpy as np
import pandas as pd
import kagglehub
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

# 1. DOWNLOAD & DATA LOADING
print("Accessing ISIC 2020 dataset...")
path = kagglehub.dataset_download("nischaydnk/isic-2020-jpg-224x224-resized")
df = pd.read_csv(os.path.join(path, "train-metadata.csv"))
image_folder = os.path.join(path, "train-image", "image")

# Requirement: Label Encoding (Standardizing targets as 0 and 1)
le = LabelEncoder()
df['target'] = le.fit_transform(df['target'])
df['label_str'] = df['target'].astype(str) # For CNN generator
df['image_path'] = df['isic_id'].apply(lambda x: os.path.join(image_folder, f"{x}.jpg"))

# 2. IMAGE & SIGNAL PREPROCESSING FUNCTION
def preprocess_image(img_path, target_size=(64, 64)):
    img = cv2.imread(img_path)
    if img is None: return None
    # Requirement: Signal Preprocessing (Denoising)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    # Requirement: Resizing
    img = cv2.resize(img, target_size)
    # Requirement: Normalization (0-1 Scaling)
    return img.astype('float32') / 255.0

# 3. PREPARE DATA FOR TASK 2 (Classical ML)
print("Preparing flattened features for Task 2...")
sample_df = df.sample(2000, random_state=42) # Sample to manage memory
X_rf = np.array([preprocess_image(p).flatten() for p in sample_df['image_path']])
y_rf = sample_df['target'].values

# Requirement: Train/Test Split (for Task 2)
X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(
    X_rf, y_rf, test_size=0.2, stratify=y_rf, random_state=42
)

# 4. PREPARE GENERATORS FOR TASK 3 (Deep Learning)
print("Preparing image generators for Task 3...")
train_df, val_df = train_test_split(sample_df, test_size=0.2, stratify=sample_df['target'], random_state=42)

# Normalization is handled by rescale=1./255
datagen = ImageDataGenerator(rescale=1./255)
train_gen = datagen.flow_from_dataframe(train_df, x_col='image_path', y_col='label_str',
                                        target_size=(224, 224), batch_size=32, class_mode='binary')
val_gen = datagen.flow_from_dataframe(val_df, x_col='image_path', y_col='label_str',
                                      target_size=(224, 224), batch_size=32, class_mode='binary', shuffle=False)

# Calculate Class Weights (Handling Imbalance)
weights = compute_class_weight('balanced', classes=np.unique(y_train_rf), y=y_train_rf)
class_weight_dict = dict(enumerate(weights))

print("\nTask 1 Complete: All requirements (Resizing, Denoising, Encoding, Splitting) met.")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

print("\n" + "="*80 + "\nTASK 2: CLASSICAL MODEL (RANDOM FOREST)\n" + "="*80)

rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf_model.fit(X_train_rf, y_train_rf)
y_pred_rf = rf_model.predict(X_test_rf)

print(classification_report(y_test_rf, y_pred_rf, target_names=['Benign', 'Malignant']))

from sklearn.metrics import confusion_matrix

# 2. Visualization: Confusion Matrix
# This shows the "Signal vs Noise" in the classification results
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test_rf, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
plt.title('Task 2: Confusion Matrix (Random Forest)')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.show()

print("\nTask 2 Visualizations Generated.")

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

print("\n" + "="*80 + "\nTASK 3: ADVANCED MODEL (CNN TRANSFER LEARNING)\n" + "="*80)

base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False

model_adv = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model_adv.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

print("Training Advanced CNN...")
history = model_adv.fit(train_gen, validation_data=val_gen, epochs=10,
                        class_weight=class_weight_dict, verbose=1)
# ============================================
# TASK 3: Advanced Deep Learning Model
# Includes: Transfer Learning and Training History Graphs
# ============================================

print("\n" + "="*80 + "\nTASK 3: ADVANCED CNN WITH LEARNING CURVES\n" + "="*80)

# (Model definition and training remains the same as previous step...)
# Assume 'history' is the variable returned by model_adv.fit()

# 1. Visualization: Training History (Learning Curves)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot Accuracy
ax1.plot(history.history['accuracy'], label='Training Accuracy', color='blue')
ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
ax1.set_title('Advanced Model: Accuracy over Epochs')
ax1.set_xlabel('Epochs')
ax1.set_ylabel('Accuracy')
ax1.legend()

# Plot Loss
ax2.plot(history.history['loss'], label='Training Loss', color='blue')
ax2.plot(history.history['val_loss'], label='Validation Loss', color='orange')
ax2.set_title('Advanced Model: Loss over Epochs')
ax2.set_xlabel('Epochs')
ax2.set_ylabel('Loss')
ax2.legend()

plt.tight_layout()
plt.show()

print("\nTask 3 Visualizations Generated.")

# ============================================
# TASK 4 & 5: Evaluation and Comparison
# Includes: ROC Curves and Metrics Comparison
# ============================================
from sklearn.metrics import roc_curve, auc, accuracy_score

print("\n" + "="*80 + "\nTASK 4 & 5: EVALUATION AND COMPARISON\n" + "="*80)

# 1. Get Predictions for CNN (Deep Learning)
# We need to get the actual labels and predictions from the validation generator
val_gen.reset()
y_true_cnn = val_gen.classes
y_pred_prob_cnn = model_adv.predict(val_gen).flatten()

# 2. Get Predictions for Random Forest (Classical)
y_pred_prob_rf = rf_model.predict_proba(X_test_rf)[:, 1]

# 3. Calculate ROC and AUC
fpr_rf, tpr_rf, _ = roc_curve(y_test_rf, y_pred_prob_rf)
auc_rf = auc(fpr_rf, tpr_rf)

fpr_cnn, tpr_cnn, _ = roc_curve(y_true_cnn, y_pred_prob_cnn)
auc_cnn = auc(fpr_cnn, tpr_cnn)

# 4. Visualization: ROC Curve Comparison
plt.figure(figsize=(10, 6))
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {auc_rf:.2f})', color='green', lw=2)
plt.plot(fpr_cnn, tpr_cnn, label=f'Advanced CNN (AUC = {auc_cnn:.2f})', color='darkorange', lw=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.title('Task 4: ROC Curve Comparison')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 5. Visualization: Final Metrics Comparison (Task 5)
# Let's compare Accuracy and AUC
model_names = ['Random Forest', 'Advanced CNN']
accuracies = [accuracy_score(y_test_rf, y_pred_rf), accuracy_score(y_true_cnn, (y_pred_prob_cnn >= 0.5).astype(int))]
aucs = [auc_rf, auc_cnn]

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x - width/2, accuracies, width, label='Accuracy', color='skyblue')
ax.bar(x + width/2, aucs, width, label='AUC Score', color='salmon')

ax.set_title('Task 5: Model Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(model_names)
ax.legend()
plt.ylim(0, 1.1)
plt.show()

print("\nTask 4 & 5 Complete: Visual comparison generated.")