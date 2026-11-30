import pandas as pd
import os
import kagglehub

path = kagglehub.dataset_download(
    "nischaydnk/isic-2020-jpg-224x224-resized"
)

csv_path = os.path.join(path, "train-metadata.csv")

df = pd.read_csv(csv_path)

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nClass Distribution:")
print(df["target"].value_counts())

print("\nClass Percentage:")
print(df["target"].value_counts(normalize=True) * 100)