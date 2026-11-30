import os
import cv2
import numpy as np
import pandas as pd
import kagglehub

# Dataset location
path = kagglehub.dataset_download(
    "nischaydnk/isic-2020-jpg-224x224-resized"
)

image_folder = os.path.join(path, "train-image")

# Find image locations
image_paths = {}

for root, dirs, files in os.walk(image_folder):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            image_id = os.path.splitext(file)[0]
            image_paths[image_id] = os.path.join(root, file)

print("Total images found:", len(image_paths))


# Image preprocessing function
def load_images(csv_file):

    df = pd.read_csv(csv_file)

    images = []
    labels = []
    missing = 0

    for index, row in df.iterrows():

        image_path = image_paths.get(row["isic_id"])

        if image_path is None:
            missing += 1
            continue

        image = cv2.imread(image_path)

        if image is None:
            missing += 1
            continue

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize image
        image = cv2.resize(image, (64, 64))

        # Normalize image
        image = image.astype("float32") / 255.0

        images.append(image)
        labels.append(row["target"])

    print("Missing or unreadable images:", missing)

    return np.array(images), np.array(labels)


# Load training images
print("\nLoading Training Images...")
X_train, y_train = load_images("train.csv")

# Load validation images
print("\nLoading Validation Images...")
X_val, y_val = load_images("validation.csv")

# Load testing images
print("\nLoading Testing Images...")
X_test, y_test = load_images("test.csv")


# Display results
print("\nTraining Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)


# Save processed data
np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)

np.save("X_val.npy", X_val)
np.save("y_val.npy", y_val)

np.save("X_test.npy", X_test)
np.save("y_test.npy", y_test)

print("\nImage preprocessing completed successfully!")