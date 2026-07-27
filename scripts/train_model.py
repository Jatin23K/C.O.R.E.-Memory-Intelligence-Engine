"""
train_model.py

Trains the Random Forest memory classification engine. Validates model predictions
on unseen holdout data, logs classification metrics, and exports feature 
importance diagnostics alongside the final serialized model.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _DIR)
from topic_tags import topic_pool


def _derive_feature_columns():
    """
    Reconstructs the one-hot encoded feature matrix column names 
    by simulating the pd.get_dummies transformation on the known topic pool.
    
    Returns:
        list: Reconstructed feature column names.
    """
    dummy_rows = [
        {
            "hardware_tier":      1,
            "interaction_depth":  1,
            "initial_importance": 0.5,
            "total_retrievals":   0,
            "avg_sentiment":      0.0,
            "topic_tag":          tag,
        }
        for tag in topic_pool
    ]
    df = pd.DataFrame(dummy_rows)
    df = pd.get_dummies(df, columns=["topic_tag"], drop_first=True)
    return list(df.columns)


def train_and_evaluate(X_train, X_test, y_train, y_test, label_encoder):
    """
    Fits the RandomForestClassifier, runs validation predictions, and returns
    the trained model object. Prints metric evaluations to the console.
    """
    # The 'balanced' class weights parameter is critical to penalize misclassifications
    # of the minor classes (DECAY/KEEP). This enforces our business strategy:
    # preventing false-positive deletions of important user memories.
    rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)

    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    return rf_model


def export_importance_diagnostics(rf_model, feature_names):
    """
    Generates, prints, and saves a feature importance plot to disk.
    Allows for interpretability verification of the rules engine.
    """
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    print("\n--- Top Features by Importance ---")
    for f in range(min(10, len(feature_names))):
        print(f"{f + 1:2d}. {feature_names[indices[f]]:<25} : {importances[indices[f]]:.4f}")

    plt.figure(figsize=(10, 6))
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    colors = plt.cm.viridis(np.linspace(0.4, 0.9, 15))

    top_k = min(15, len(feature_names))
    top_indices = indices[:top_k][::-1]
    top_importances = importances[top_indices]
    top_names = [feature_names[i] for i in top_indices]

    bars = plt.barh(range(top_k), top_importances, color=colors, edgecolor='none', height=0.6)
    plt.yticks(range(top_k), top_names, fontsize=10, fontweight='semibold')
    plt.xlabel('Importance Score', fontsize=11, fontweight='bold', labelpad=10)
    plt.title('C.O.R.E. Memory Engine — Random Forest Feature Importances', fontsize=13, fontweight='bold', pad=15)

    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
                 va='center', ha='left', fontsize=9, fontweight='semibold', color='#333333')

    plt.tight_layout()
    output_chart_path = os.path.join(_DIR, '../docs/feature_importances.png')
    os.makedirs(os.path.dirname(output_chart_path), exist_ok=True)
    plt.savefig(output_chart_path, dpi=300)
    print(f"Feature importance chart saved to {os.path.abspath(output_chart_path)}")


def main():
    """
    Main orchestrator for loading data, training model, evaluating metrics,
    exporting diagnostics, and serializing model artifacts.
    """
    print("1. Loading Preprocessed Data...")
    try:
        X_train, X_test, y_train, y_test = joblib.load('processed_data.pkl')
        label_encoder = joblib.load('label_encoder.pkl')
    except FileNotFoundError:
        print("Error: Preprocessed artifacts not found. Run preprocess.py first.")
        sys.exit(1)

    print("2. Training Memory Engine Classifier...")
    rf_model = train_and_evaluate(X_train, X_test, y_train, y_test, label_encoder)

    print("3. Exporting Feature Importance Diagnostics...")
    feature_names = _derive_feature_columns()
    export_importance_diagnostics(rf_model, feature_names)

    print("\n4. Exporting Trained Model...")
    joblib.dump(rf_model, 'core_rf_model.pkl')
    print("Engine saved as core_rf_model.pkl. Phase 4 Complete.")


if __name__ == "__main__":
    main()