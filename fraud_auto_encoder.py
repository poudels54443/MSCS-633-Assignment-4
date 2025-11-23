"""
fraud_autoencoder_pyod.py

Builds and evaluates a fraud detection model using an AutoEncoder from PyOD
on the Kaggle Credit Card Fraud Detection dataset.

Assumes `creditcard.csv` is in the same directory as this script.

Author: Safal Poudel
Course: MSCS 633 - Advanced Artificial Intelligence
Assignment: Hands-On Assignment 4 – Use Unsupervised Deep Learning Algorithm to Detect Fraud with PyOD
Instructor: Prof. Ulrich Vouama
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_fscore_support,
)

from pyod.models.auto_encoder import AutoEncoder


def load_data(csv_path: str = "creditcard.csv") -> pd.DataFrame:
    """
    Load the credit card fraud dataset from a CSV file.

    Parameters
    ----------
    csv_path : str
        Path to the creditcard.csv file.

    Returns
    -------
    df : pd.DataFrame
        Loaded dataset.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")
    df = pd.read_csv(csv_path)
    return df


def preprocess_data(df: pd.DataFrame):
    """
    Preprocess the dataset:
    - Separate features and labels.
    - Standardize numeric features.
    - Create stratified train/test splits.

    The dataset has:
      - Feature columns: Time, V1...V28, Amount
      - Target column: Class (0 = normal, 1 = fraud)
    """
    # Separate features and target
    X = df.drop(columns=["Class"])
    y = df["Class"].values

    # Scale features (AutoEncoder is sensitive to feature scales)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Stratified split to preserve fraud/non-fraud proportion
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, scaler


def build_autoencoder(contamination: float = 0.0017) -> AutoEncoder:
    """
    Create an AutoEncoder model from PyOD (version 2.0.5).

    Parameters
    ----------
    contamination : float
        Expected fraction of outliers (frauds) in the data.

    Returns
    -------
    model : AutoEncoder
        Configured AutoEncoder instance.
    """
    hidden_neuron_list = [64, 32, 32, 64]

    model = AutoEncoder(
        contamination=contamination,
        preprocessing=False,         
        lr=1e-3,
        epoch_num=50,               
        batch_size=256,
        optimizer_name="adam",
        device=None,                 
        random_state=42,
        use_compile=False,
        compile_mode="default",
        verbose=1,
        optimizer_params={"weight_decay": 1e-5},
        hidden_neuron_list=hidden_neuron_list,
        hidden_activation_name="relu",
        batch_norm=True,
        dropout_rate=0.1,
    )
    return model


def train_and_evaluate(X_train, X_test, y_train, y_test, contamination: float):
    """
    Train the AutoEncoder on training data and evaluate on test data.

    Returns
    -------
    model : AutoEncoder
        Trained model.
    metrics : dict
        Evaluation metrics for the test set.
    scores : np.ndarray
        Anomaly scores for the test set.
    y_pred : np.ndarray
        Binary predictions for the test set (0 = normal, 1 = fraud).
    """
    model = build_autoencoder(contamination=contamination)

    print("[INFO] Fitting AutoEncoder on training data...")
    model.fit(X_train)

    print("[INFO] Predicting on test data...")
    # PyOD uses: 0 = inlier, 1 = outlier
    y_pred = model.predict(X_test)
    scores = model.decision_function(X_test)  # higher scores = more abnormal

    print("[INFO] Computing evaluation metrics...")
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", pos_label=1
    )

    try:
        auc = roc_auc_score(y_test, scores)
    except ValueError:
        auc = float("nan")

    metrics = {
        "confusion_matrix": cm,
        "classification_report": report,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
    }

    return model, metrics, scores, y_pred


def plot_score_distribution(y_test, scores, output_path: str | None = None):
    """
    Plot the distribution of anomaly scores for normal vs fraud samples.

    Parameters
    ----------
    y_test : np.ndarray
        True labels for the test data.
    scores : np.ndarray
        Anomaly scores from the AutoEncoder.
    output_path : str, optional
        If provided, saves the plot to this path instead of showing it.
    """
    plt.figure(figsize=(8, 5))
    plt.hist(scores[y_test == 0], bins=50, alpha=0.6, label="Normal (Class 0)")
    plt.hist(scores[y_test == 1], bins=50, alpha=0.6, label="Fraud (Class 1)")
    plt.xlabel("Anomaly score")
    plt.ylabel("Count")
    plt.title("AutoEncoder Anomaly Score Distribution")
    plt.legend()
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"[INFO] Saved score distribution plot to {output_path}")
        plt.close()
    else:
        plt.show()


def main():
    """Main entry point: load data, train model, evaluate, and save outputs."""
    print("[INFO] Loading dataset from creditcard.csv...")
    df = load_data("creditcard.csv")
    print("[INFO] Dataset shape:", df.shape)
    print("[INFO] Fraud count:", df["Class"].sum())
    print("[INFO] Non-fraud count:", len(df) - df["Class"].sum())

    print("[INFO] Preprocessing data...")
    X_train, X_test, y_train, y_test, _ = preprocess_data(df)

    contamination = 0.0017  # approximate fraud rate in the dataset
    print("[INFO] Training and evaluating model...")
    model, metrics, scores, y_pred = train_and_evaluate(
        X_train, X_test, y_train, y_test, contamination=contamination
    )

    print("\n====== Confusion Matrix (Test Set) ======")
    print(metrics["confusion_matrix"])

    print("\n====== Classification Report (Test Set) ======")
    print(metrics["classification_report"])

    print(f"Precision (fraud class): {metrics['precision']:.4f}")
    print(f"Recall    (fraud class): {metrics['recall']:.4f}")
    print(f"F1-score  (fraud class): {metrics['f1']:.4f}")
    print(f"ROC-AUC                 : {metrics['roc_auc']:.4f}")


    # Save anomaly score distribution plot
    plot_score_distribution(y_test, scores, output_path="score_distribution.png")


if __name__ == "__main__":
    main()
