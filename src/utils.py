# src/utils.py

import os
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# ── REPRODUCIBILITY SEED ─────────────────────────────────────────────────────
SEED = 42

def set_seed(seed=SEED):
    """Lock all randomness sources."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ── DATA LOADING ──────────────────────────────────────────────────────────────
def load_data(filepath):
    """
    Load CSV dataset.
    Assumes last column is the target variable.
    Returns X (features) and y (labels) as numpy arrays.
    """
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"[INFO] Columns: {list(df.columns)}")
    print(f"[INFO] Missing values:\n{df.isnull().sum()}\n")

    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    feature_names = list(df.columns[:-1])
    return X, y, feature_names


# ── TRAIN/TEST SPLIT ──────────────────────────────────────────────────────────
def split_data(X, y, test_size=0.2, seed=SEED):
    """
    Stratified split to preserve class distribution in small datasets.
    This is critical — random splits on small data can create imbalanced folds.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
        stratify=y        # KEY: preserves class ratio in both splits
    )
    print(f"[INFO] Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


# ── FEATURE SCALING ───────────────────────────────────────────────────────────
def scale_features(X_train, X_test):
    """
    Fit scaler ONLY on train data. Transform both.
    Never fit on test — that is data leakage.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


# ── MODEL PERSISTENCE ─────────────────────────────────────────────────────────
def save_artifact(obj, path):
    """Save any object (model, scaler) using joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)
    print(f"[SAVED] {path}")


def load_artifact(path):
    """Load a saved artifact."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Artifact not found: {path}")
    return joblib.load(path)