import os
import kagglehub

path = kagglehub.dataset_download(
    "nischaydnk/isic-2020-jpg-224x224-resized"
)

print("Dataset Location:", path)

print("\nDataset Files and Folders:")

for item in os.listdir(path):
    print(item)