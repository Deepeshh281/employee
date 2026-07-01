from pathlib import Path
import pickle

# Folder where imp.py is located
BASE_DIR = Path(__file__).resolve().parent

# Model path
model_path = BASE_DIR / "final_xgboost_model.pkl"

print("Looking for model at:", model_path)

with open(model_path, "rb") as file:
    model = pickle.load(file)

print("Model loaded successfully!")