import kagglehub

print("Downloading TESS dataset...")
path = kagglehub.dataset_download("ejlok1/toronto-emotional-speech-set-tess")
print(f"Dataset downloaded to: {path}")
print("Update your .env file with this path as 'emotion_prediction'")