# ═══════════════════════════════════════════════════════════════════════════════
# WHAT: Leak-Free MNAR Imputation & Stratified Feature Matrix Preparation
# WHY:  90% of edge memories have zero retrieval history. Using KNN or Mean
#       imputation would fabricate emotional intensity; imputing 0.0 reflects
#       domain reality (unaccessed = neutral). Crucially, train_test_split runs
#       BEFORE fitting StandardScaler so test-set statistics never leak into
#       training. Stratified splitting preserves KEEP / DECAY / BIN class ratios.
# ═══════════════════════════════════════════════════════════════════════════════

"""
preprocess.py

Cleans, imputes, splits, and scales the C.O.R.E. memory features without
train/test leakage. Saves preprocessing artifacts for training and edge inference.
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

_DIR = os.path.dirname(os.path.abspath(__file__))


def preprocess_pipeline(raw_data_path):
    """
    Executes the leak-free preprocessing pipeline:
    - Loads SQL-exported training dataset
    - Imputes missing sentiment logs (90% sparse unretrieved memories -> 0.0)
    - One-hot encodes categorical topic tags (drop_first=True)
    - Performs stratified 80/20 split BEFORE scaling
    - Fits StandardScaler strictly on X_train and transforms X_test
    """
    df = pd.read_csv(raw_data_path, na_values=["NULL", ""])

    df["avg_sentiment"] = df["avg_sentiment"].fillna(0.0)
    df = pd.get_dummies(df, columns=["topic_tag"], drop_first=True)

    label_encoder = LabelEncoder()
    df["target"] = label_encoder.fit_transform(df["cron_decision"])

    X = df.drop(columns=["memory_id", "cron_decision", "target"])
    y = df["target"]

    # Split FIRST to guarantee zero train/test statistics leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    return (X_train, X_test, y_train, y_test), scaler, label_encoder


if __name__ == "__main__":
    print("Initializing Leak-Free Preprocessing Pipeline...")

    raw_csv = os.path.join(_DIR, "..", "data", "master_training_data.csv")
    matrices, scaler_obj, encoder_obj = preprocess_pipeline(raw_csv)

    print("Exporting processed matrices and artifacts to disk...")
    joblib.dump(matrices, os.path.join(_DIR, "processed_data.pkl"))
    joblib.dump(scaler_obj, os.path.join(_DIR, "scaler.pkl"))
    joblib.dump(encoder_obj, os.path.join(_DIR, "label_encoder.pkl"))

    print("Pipeline Execution Complete. Artifacts saved.")
