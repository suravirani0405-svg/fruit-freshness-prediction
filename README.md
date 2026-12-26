# Fruit Freshness Prediction

A machine learning web app that classifies fruit images as Fresh, Semi-Fresh, or Rotten.

## App Preview

![Fruit Freshness Prediction App](assets/app-prediction.png)

The app displays the uploaded image, predicted freshness class, and model probabilities for all three classes.

## How it works

- Extracts color, texture, and shape features from an uploaded image.
- Uses a trained Random Forest model to predict freshness.
- Displays the predicted class and model probabilities in a Streamlit app.

## Model results

- Test accuracy: 91.15%
- Test macro F1 score: 91.01%

These results come from a held-out test split. Predictions on new images may vary.

## Run locally

From the project folder, install the dependencies and start the app:

```powershell
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Project structure

- `app/` — Streamlit interface
- `assets/` — App preview screenshot
- `src/` — Feature extraction and prediction
- `models/` — Trained model and feature names
- `notebooks/` — Exploration, training, and prediction tests