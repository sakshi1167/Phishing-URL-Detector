"""Load a trained model and classify a URL without contacting the URL."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from feature_extraction import FEATURE_COLUMNS, extract_features, normalize_url


MODEL_PATH = Path(__file__).resolve().parent / "models" / "phishing_model.joblib"


def predict_url(url: str, model_path: Path = MODEL_PATH) -> dict[str, object]:
    """Return a phishing classification and probability for one URL."""
    normalized_url = normalize_url(url)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train it first with: python train_model.py"
        )

    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("The model file is not a valid phishing detector artifact.")
    model = artifact["model"]
    saved_feature_names = artifact.get("feature_names")
    if saved_feature_names is not None and tuple(saved_feature_names) != tuple(FEATURE_COLUMNS):
        raise ValueError(
            "The model was saved with a different feature layout. Retrain the model."
        )
    feature_row = pd.DataFrame(
        [extract_features(normalized_url)],
        columns=FEATURE_COLUMNS,
    )
    predicted_label = int(model.predict(feature_row)[0])
    probabilities = model.predict_proba(feature_row)[0]
    class_probabilities = {
        int(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }
    phishing_probability = class_probabilities.get(0, 0.0)

    if predicted_label == 0:
        prediction = "Potentially phishing"
        risk = "High" if phishing_probability >= 0.75 else "Elevated"
    else:
        prediction = "Classified as legitimate"
        risk = "Moderate" if phishing_probability >= 0.25 else "Lower"

    return {
        "url": normalized_url,
        "label": predicted_label,
        "prediction": prediction,
        "risk": risk,
        "phishing_probability": phishing_probability,
        "features": feature_row.iloc[0].to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a URL with the trained phishing model.")
    parser.add_argument("url", help="URL to analyze; the URL is not visited.")
    args = parser.parse_args()

    try:
        result = predict_url(args.url)
    except (ValueError, FileNotFoundError, KeyError, OSError) as error:
        parser.error(str(error))

    print(f"URL: {result['url']}")
    print(f"Prediction: {result['prediction']}")
    print(f"Risk indicator: {result['risk']}")
    print(
        "Model phishing score (not calibrated): "
        f"{result['phishing_probability']:.1%}"
    )


if __name__ == "__main__":
    main()
