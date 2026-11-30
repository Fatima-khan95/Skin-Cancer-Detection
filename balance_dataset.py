import pandas as pd
import os
import kagglehub
from sklearn.model_selection import GroupShuffleSplit

# Load dataset
path = kagglehub.dataset_download(
    "nischaydnk/isic-2020-jpg-224x224-resized"
)

df = pd.read_csv(
    os.path.join(path, "train-metadata.csv")
)

# Select required columns
df = df[["isic_id", "patient_id", "target"]]

# Split dataset into training and remaining data
split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, remaining_idx = next(
    split.split(df, groups=df["patient_id"])
)

train = df.iloc[train_idx]
remaining = df.iloc[remaining_idx]

# Split remaining data into validation and testing
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    split2.split(
        remaining,
        groups=remaining["patient_id"]
    )
)

val = remaining.iloc[val_idx]
test = remaining.iloc[test_idx]

# Separate training classes
benign = train[train["target"] == 0]
malignant = train[train["target"] == 1]

# Balance training dataset
benign = benign.sample(
    n=len(malignant),
    random_state=42
)

balanced_train = pd.concat([benign, malignant])

# Shuffle training records
balanced_train = balanced_train.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Display results
print("Balanced Training Dataset:")
print(balanced_train["target"].value_counts())

print("\nValidation Dataset:")
print(val["target"].value_counts())

print("\nTesting Dataset:")
print(test["target"].value_counts())

# Save datasets
balanced_train.to_csv("train.csv", index=False)
val.to_csv("validation.csv", index=False)
test.to_csv("test.csv", index=False)

print("\nDatasets saved successfully!")