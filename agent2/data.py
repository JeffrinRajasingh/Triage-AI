import kagglehub

# Download latest version
path = kagglehub.dataset_download("ihssanened/mimic-iii-clinical-databaseopen-access")

print("Path to dataset files:", path)