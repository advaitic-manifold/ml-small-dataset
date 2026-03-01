# src/predict.py
"""
USAGE:
    python src/predict.py --model rf --input "5.1,3.5,1.4,0.2"
    python src/predict.py --model svm --input "6.7,3.0,5.2,2.3"
"""

import argparse
import numpy as np
from utils import load_artifact


def predict_single(model_name, raw_input):
    """
    Load saved model + scaler, predict a single sample.
    raw_input: comma-separated string of feature values.
    """
    # Load artifacts
    model  = load_artifact(f"models/model_{model_name}.pkl")
    scaler = load_artifact(f"models/scaler_{model_name}.pkl")

    # Parse input
    try:
        features = np.array([float(x) for x in raw_input.split(",")]).reshape(1, -1)
    except ValueError:
        raise ValueError("Input must be comma-separated numbers. E.g.: '5.1,3.5,1.4,0.2'")

    # Scale using the SAME scaler fitted during training
    features_scaled = scaler.transform(features)

    # Predict
    prediction = model.predict(features_scaled)[0]

    # Probability (if model supports it)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features_scaled)[0]
        print(f"\n[RESULT] Predicted Class : {prediction}")
        print(f"[RESULT] Probabilities   : {dict(enumerate(np.round(proba, 4)))}")
    else:
        print(f"\n[RESULT] Predicted Class : {prediction}")

    return prediction


def main():
    parser = argparse.ArgumentParser(description="Predict using saved ML model")
    parser.add_argument("--model", type=str, required=True, help="Model name: rf | svm | lr")
    parser.add_argument("--input", type=str, required=True, help="Comma-separated feature values")
    args = parser.parse_args()

    predict_single(args.model, args.input)


if __name__ == "__main__":
    main()