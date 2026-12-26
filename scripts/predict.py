# ═══════════════════════════════════════════════════════════════════════════════
# WHAT: Deterministic Feature Alignment Invariant for Production Edge Inference
# WHY:  In live edge production, single-row memory payloads passed into pd.get_dummies
#       generate a single column, causing catastrophic shape mismatch crashes against
#       the trained model matrix. _derive_feature_columns() simulates pd.get_dummies
#       across the known static topic pool, reconstructing the exact 24-feature matrix
#       structure without leaking training set data or requiring heavy database joins.
# ═══════════════════════════════════════════════════════════════════════════════

"""
predict.py — C.O.R.E. Memory Inference Engine
==============================================
Loads trained artifacts and predicts the lifecycle decision
(KEEP / DECAY / BIN) for a given memory record.

Usage
-----
# Default sample (nostalgia tag, never retrieved — expected: BIN)
python predict.py

# Custom memory profile
python predict.py --topic health --tier 1 --depth 14 --importance 0.88 --retrievals 6 --sentiment 0.72

# Low-value mobile memory (expected: BIN)
python predict.py --topic nostalgia --tier 2 --depth 2 --importance 0.15 --retrievals 0 --sentiment 0.0

# High-value desktop memory (expected: KEEP)
python predict.py --topic family --tier 1 --depth 18 --importance 0.92 --retrievals 8 --sentiment 0.85

Valid topic tags
----------------
work, education, hobbies, personal_growth, finance,
venting, joy, reflection, anxiety, gratitude,
family, friendship, romance, mentorship, nostalgia,
health, fitness, travel, chores, planning
"""

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH   = os.path.join(_DIR, "core_rf_model.pkl")
SCALER_PATH  = os.path.join(_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(_DIR, "label_encoder.pkl")
DATA_PATH    = os.path.join(_DIR, "processed_data.pkl")

sys.path.insert(0, _DIR)
from topic_tags import topic_pool  # noqa: E402

# Descriptions of memory status classifications for business interpretation
DECISION_RATIONALE = {
    "KEEP": (
        "High-value memory. Retained in active storage — "
        "this memory actively shapes C.O.R.E. behaviour."
    ),
    "DECAY": (
        "Fading memory. Scheduled for re-evaluation at the next "
        "cron cycle (Day 30 / 60 / 90). Score will be recalculated."
    ),
    "BIN": (
        "Low-value memory. Staged for deletion on the Edge node. "
        "Hard deletion requires explicit user authorization."
    ),
}


def _derive_feature_columns():
    """
    Replicates the pd.get_dummies(drop_first=True) step from preprocess.py
    using the known topic_pool. This ensures that the generated feature columns
    match the exact order and composition of the training matrix.
    
    Returns:
        list: Ordered feature column names.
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


def load_artifacts():
    """
    Loads serialized Random Forest model, StandardScaler, and LabelEncoder.
    Derives feature column structure for incoming requests.

    Returns:
        tuple: (rf_model, scaler, label_encoder, feature_cols)
    """
    missing = [p for p in [MODEL_PATH, SCALER_PATH, ENCODER_PATH]
               if not os.path.exists(p)]
    if missing:
        for p in missing:
            print(f"  MISSING: {os.path.basename(p)}")
        print("\nRun preprocess.py then train_model.py first.")
        sys.exit(1)

    rf_model      = joblib.load(MODEL_PATH)
    scaler        = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    feature_cols  = _derive_feature_columns()

    return rf_model, scaler, label_encoder, feature_cols


def build_feature_vector(topic_tag, hardware_tier, interaction_depth,
                          initial_importance, total_retrievals, avg_sentiment,
                          feature_cols):
    """
    Constructs a single-row DataFrame representing the input features.
    
    Aligns the one-hot encoded categorical topic tags with the original training
    feature space by dynamically matching dummy columns.
    """
    row = {
        "hardware_tier":      hardware_tier,
        "interaction_depth":  interaction_depth,
        "initial_importance": initial_importance,
        "total_retrievals":   total_retrievals,
        "avg_sentiment":      avg_sentiment,
    }

    for col in feature_cols:
        if col.startswith("topic_tag_"):
            tag = col.replace("topic_tag_", "")
            row[col] = 1 if tag == topic_tag else 0

    df = pd.DataFrame([row])
    
    # Reindexing is required to guarantee that the columns are ordered exactly
    # as they were during fit_transform on the scaler.
    df = df.reindex(columns=feature_cols, fill_value=0)
    return df


def predict(topic_tag, hardware_tier, interaction_depth,
            initial_importance, total_retrievals, avg_sentiment):
    """
    Applies the full pipeline transformation (scaling and dummy reconstruction)
    to a single query, runs inference, and returns predicted label with probabilities.

    Returns:
        tuple: (predicted_label_string, confidence_percentage_dict)
    """
    rf_model, scaler, label_encoder, feature_cols = load_artifacts()

    X = build_feature_vector(
        topic_tag         = topic_tag,
        hardware_tier     = hardware_tier,
        interaction_depth = interaction_depth,
        initial_importance= initial_importance,
        total_retrievals  = total_retrievals,
        avg_sentiment     = avg_sentiment,
        feature_cols      = feature_cols,
    )

    X_scaled   = scaler.transform(X)
    pred_proba = rf_model.predict_proba(X_scaled)[0]
    classes    = list(label_encoder.classes_)

    # Enforce the same asymmetric high-confidence purge gate as train_model.py:
    # Only emit BIN when P(BIN) >= 0.70; otherwise assign the higher-probability
    # non-BIN class (KEEP or DECAY) to suppress catastrophic KEEP -> BIN deletions.
    bin_idx   = classes.index("BIN")
    keep_idx  = classes.index("KEEP")
    decay_idx = classes.index("DECAY")
    if pred_proba[bin_idx] >= 0.70:
        pred_label = "BIN"
    else:
        pred_label = "KEEP" if pred_proba[keep_idx] >= pred_proba[decay_idx] else "DECAY"

    confidence = {cls: round(prob * 100, 1)
                  for cls, prob in zip(classes, pred_proba)}

    return pred_label, confidence


def print_result(args, decision, confidence):
    """
    Renders user-friendly prediction metrics and decision explanations
    with a text-based ASCII confidence chart.
    """
    print()
    print("=" * 58)
    print("  C.O.R.E. MEMORY INFERENCE ENGINE")
    print("=" * 58)
    print("  Memory Profile (Input):")
    print(f"    topic_tag          : {args.topic}")
    print(f"    hardware_tier      : {args.tier}  "
          f"({'Desktop' if args.tier == 1 else 'Mobile' if args.tier == 2 else 'Peripheral'})")
    print(f"    interaction_depth  : {args.depth}")
    print(f"    initial_importance : {args.importance}")
    print(f"    total_retrievals   : {args.retrievals}")
    print(f"    avg_sentiment      : {args.sentiment}")
    print("-" * 58)
    print(f"  DECISION  : {decision}")
    print(f"  RATIONALE : {DECISION_RATIONALE[decision]}")
    print()
    print("  Confidence Breakdown:")
    for cls, pct in sorted(confidence.items(), key=lambda x: -x[1]):
        filled = int(pct / 5)
        bar    = "#" * filled + "." * (20 - filled)
        print(f"    {cls:<6}  {bar}  {pct:>5}%")
    print("=" * 58)
    print()


def main():
    """
    Loads command line arguments and prints inference results.
    """
    parser = argparse.ArgumentParser(
        description="C.O.R.E. Memory Inference Engine — predict lifecycle "
                    "decision (KEEP / DECAY / BIN) for a memory record.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--topic",      type=str,   default="nostalgia",
        help="Topic tag (default: nostalgia)",
    )
    parser.add_argument(
        "--tier",       type=int,   default=2,
        help="Hardware tier: 1=Desktop, 2=Mobile, 3=Peripheral (default: 2)",
    )
    parser.add_argument(
        "--depth",      type=int,   default=3,
        help="Interaction depth — conversational turns (default: 3)",
    )
    parser.add_argument(
        "--importance", type=float, default=0.2,
        help="Initial importance score [0.0–1.0] (default: 0.2)",
    )
    parser.add_argument(
        "--retrievals", type=int,   default=0,
        help="Total retrieval count — 0 means never accessed (default: 0)",
    )
    parser.add_argument(
        "--sentiment",  type=float, default=0.0,
        help="Avg feedback sentiment [-1.0–1.0] — 0.0 if never retrieved (default: 0.0)",
    )

    args = parser.parse_args()

    decision, confidence = predict(
        topic_tag         = args.topic,
        hardware_tier     = args.tier,
        interaction_depth = args.depth,
        initial_importance= args.importance,
        total_retrievals  = args.retrievals,
        avg_sentiment     = args.sentiment,
    )

    print_result(args, decision, confidence)


if __name__ == "__main__":
    main()
