# src/train.py
"""
USAGE:
    python src/train.py --data data/dataset.csv --model rf
    python src/train.py --data data/dataset.csv --model svm
    python src/train.py --data data/dataset.csv --model lr
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (safe for all environments)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from utils import (
    set_seed, load_data, split_data,
    scale_features, save_artifact, SEED
)


# ── MODEL REGISTRY ────────────────────────────────────────────────────────────
def get_model(model_name):
    """
    Central registry. Adding a model = one line here.
    random_state pinned to SEED for reproducibility.
    """
    models = {
        "rf":  RandomForestClassifier(n_estimators=100, random_state=SEED),
        "svm": SVC(kernel="rbf", probability=True, random_state=SEED),
        "lr":  LogisticRegression(max_iter=200, random_state=SEED),
    }
    if model_name not in models:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(models.keys())}")
    return models[model_name]


# ── EVALUATION ────────────────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, label_names=None):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n" + "="*50)
    print(f"  TEST ACCURACY : {acc:.4f} ({acc*100:.2f}%)")
    print("="*50)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_names))
    return y_pred, acc


def plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix — {model_name.upper()}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "models", f"confusion_matrix_{model_name}.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")


def cross_validate(model, X_train, y_train, cv=5):
    """
    Stratified K-Fold CV on training data.
    Essential for small datasets — single train/test split is unreliable.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X_train, y_train, cv=skf, scoring="accuracy")
    print(f"\nCross-Validation ({cv}-Fold):")
    print(f"  Fold Scores : {np.round(scores, 4)}")
    print(f"  Mean ± Std  : {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train ML model on small dataset")
    parser.add_argument("--data",  type=str, required=True,  help="Path to CSV file")
    parser.add_argument("--model", type=str, default="rf",   help="Model: rf | svm | lr")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test split ratio")
    args = parser.parse_args()

    # 1. Lock randomness
    set_seed(SEED)

    # 2. Load data
    X, y, feature_names = load_data(args.data)

    # 3. Split (stratified)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=args.test_size)

    # 4. Scale
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    # 5. Build model
    model = get_model(args.model)
    print(f"\n[INFO] Training model: {args.model.upper()}")

    # 6. Cross-validate on train
    cross_validate(model, X_train_sc, y_train)

    # 7. Fit on full train set
    model.fit(X_train_sc, y_train)

    # 8. Evaluate on held-out test
    y_pred, acc = evaluate(model, X_test_sc, y_test)

    # 9. Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, args.model)

    # 10. Save model + scaler
    save_artifact(model,  f"../models/model_{args.model}.pkl")
    save_artifact(scaler, f"../models/scaler_{args.model}.pkl")

    print("\n[DONE] Training complete.\n")


if __name__ == "__main__":
    main()