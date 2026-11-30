import kagglehub

path = kagglehub.dataset_download(
    "nischaydnk/isic-2020-jpg-224x224-resized"
)

print("Dataset downloaded successfully")
print("Dataset location:", path)