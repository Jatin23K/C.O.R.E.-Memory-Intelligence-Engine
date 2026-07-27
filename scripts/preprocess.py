"""
preprocess.py

Cleans, imputes, and transforms the raw SQL-extracted C.O.R.E. memory features
into scaled training matrices. Saves preprocessing artifacts for model training
and downstream inference.
"""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def preprocess_pipeline(raw_data_path):
    """
    Executes the full preprocessing pipeline:
    - Loads SQL view extraction
    - Imputes missing sentiment logs
    - One-hot encodes categorical topic tags
    - Scales numerical features
    - Performs stratified training/validation split

    Returns:
        tuple: (X_train, X_test, y_train, y_test), scaler, label_encoder
    """
    df = pd.read_csv(raw_data_path)

    # Memories that were never accessed by the user (90% of the dataset) 
    # default to a neutral sentiment score of 0.0 during system imputation.
    df['avg_sentiment'] = df['avg_sentiment'].fillna(0.0)

    # Convert thematic topic tags into one-hot numeric flags, dropping 
    # the first category alphabetically to avoid multicollinearity.
    df = pd.get_dummies(df, columns=['topic_tag'], drop_first=True)

    label_encoder = LabelEncoder()
    df['target'] = label_encoder.fit_transform(df['cron_decision'])

    X = df.drop(columns=['memory_id', 'cron_decision', 'target'])
    y = df['target']

    # StandardScaler is used to normalize interaction_depth across hardware tiers,
    # as high-compute devices show significantly higher conversational turns than peripherals.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Class imbalance exists (BIN represents ~60% of the target labels). 
    # Stratified splitting preserves target ratios in train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    return (X_train, X_test, y_train, y_test), scaler, label_encoder


if __name__ == "__main__":
    print("Initializing Preprocessing Pipeline...")
    
    raw_csv = '../data/master_training_data.csv'
    matrices, scaler_obj, encoder_obj = preprocess_pipeline(raw_csv)
    
    print("Exporting processed matrices and artifacts to disk...")
    joblib.dump(matrices, 'processed_data.pkl')
    joblib.dump(scaler_obj, 'scaler.pkl')
    joblib.dump(encoder_obj, 'label_encoder.pkl')
    
    print("Pipeline Execution Complete. Artifacts saved.")