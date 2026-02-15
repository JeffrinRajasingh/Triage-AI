import kagglehub

# Download latest version
path = kagglehub.dataset_download("ilkeryildiz/emergency-service-triage-application")

print("Path to dataset files:", path)