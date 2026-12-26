from pathlib import Path
import json

import joblib
import pandas as pd

from src.feature_extraction import extract_features


PROJECT_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(
    PROJECT_DIR / "models" / "fruit_freshness_rf.joblib"
)

with open(PROJECT_DIR / "models" / "feature_names.json") as f:
    feature_names = json.load(f)


def predict_freshness(image_path):
    features = extract_features(str(image_path))

    input_df = pd.DataFrame([features])[feature_names]

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    return {
        "prediction": prediction,
        "probabilities": dict(zip(model.classes_, probabilities))
    }