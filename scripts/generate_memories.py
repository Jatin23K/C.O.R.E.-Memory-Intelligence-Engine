# ═══════════════════════════════════════════════════════════════════════════════
# WHAT: Topic-Weighted Ebbinghaus Cold-Start Memory Generator (Postgres + CSV)
# WHY:  C.O.R.E. Memory Management targets Phase 2 local edge nodes, so live
#       personal conversations cannot be harvested pre-deployment. Instead of
#       rolling labels solely from hardware_tier, this generator computes an
#       Ebbinghaus retention score R(t) = exp(-lambda_topic * age / S) driven by
#       topic_tag decay half-lives (health/family slow vs. nostalgia/chores fast),
#       initial_importance, interaction_depth, 90% sparse retrieval logs, and
#       stochastic noise — producing realistic KEEP / DECAY / BIN labels.
# ═══════════════════════════════════════════════════════════════════════════════

import argparse
import json
import os
import uuid
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
rng = np.random.default_rng(42)

_DIR = os.path.dirname(os.path.abspath(__file__))

# Topic-specific Ebbinghaus decay rates (lower lambda = slower decay = higher retention)
TOPIC_DECAY_LAMBDA = {
    "health": 0.15,
    "family": 0.15,
    "finance": 0.20,
    "work": 0.25,
    "education": 0.25,
    "personal_growth": 0.28,
    "planning": 0.30,
    "romance": 0.35,
    "mentorship": 0.35,
    "friendship": 0.38,
    "fitness": 0.40,
    "reflection": 0.45,
    "travel": 0.50,
    "hobbies": 0.55,
    "gratitude": 0.55,
    "joy": 0.55,
    "anxiety": 0.65,
    "venting": 0.75,
    "nostalgia": 0.80,
    "chores": 0.90,
}

CONFIG = {
    "distributions": {
        "mobile": {
            "hardware_tier": 2,
            "interaction_depth_lam": 2.5,
            "importance_a": 2,
            "importance_b": 6,
        },
        "desktop": {
            "hardware_tier": 1,
            "interaction_depth_lam": 15.0,
            "importance_a": 6,
            "importance_b": 2,
        },
        "home_hub": {
            "hardware_tier": 3,
            "interaction_depth_lam": 5.0,
            "importance_mu": 0.5,
            "importance_sigma": 0.12,
        },
    },
    "rows_per_node": 5000,
    "retrieval_rate": 0.10,  # 90% edge sparsity: only 10% of memories are ever retrieved
}


def compute_ebbinghaus_decisions(
    topic_tags: np.ndarray,
    importance: np.ndarray,
    depth: np.ndarray,
    retrievals: np.ndarray,
    sentiment: np.ndarray,
    age_days: np.ndarray,
) -> np.ndarray:
    """Computes KEEP / DECAY / BIN labels from Ebbinghaus retention R(t) + behavioral noise."""
    lambdas = np.array([TOPIC_DECAY_LAMBDA.get(t, 0.50) for t in topic_tags], dtype=np.float64)
    sent_boost = np.where(np.isnan(sentiment), 0.0, np.abs(sentiment))
    strength = 0.35 + (1.6 * importance) + (0.04 * depth) + (0.75 * retrievals) + (0.35 * sent_boost)
    retention = np.exp(-lambdas * (age_days / 25.0) / np.maximum(strength, 0.2))
    noisy_retention = retention + rng.normal(0.0, 0.08, size=len(topic_tags))

    return np.where(
        noisy_retention >= 0.58,
        "KEEP",
        np.where(noisy_retention >= 0.34, "DECAY", "BIN"),
    )


def generate_offline_csv(output_csv: str) -> None:
    """Generates a 30,000-row reproducible cold-start dataset directly to CSV (no DB required)."""
    with open(os.path.join(_DIR, "pools", "topic_tags.json"), "r", encoding="utf-8") as f:
        topic_tags_pool = json.load(f)

    # 6 simulated edge nodes across 3 hardware tiers (5,000 rows each = 30,000 total)
    node_specs = [
        ("desktop", 2),
        ("mobile", 2),
        ("home_hub", 2),
    ]
    frames = []
    for behavior, count in node_specs:
        params = CONFIG["distributions"][behavior]
        for _ in range(count):
            n = CONFIG["rows_per_node"]
            depth = np.clip(rng.poisson(lam=params["interaction_depth_lam"], size=n), 1, 100)
            if behavior == "home_hub":
                importance = np.clip(rng.normal(params["importance_mu"], params["importance_sigma"], n), 0.0, 1.0).round(2)
            else:
                importance = np.clip(rng.beta(params["importance_a"], params["importance_b"], n), 0.0, 1.0).round(2)

            topics = rng.choice(topic_tags_pool, size=n)
            # 90% sparsity: only ~10% of memories have retrieval logs
            is_retrieved = rng.random(n) < CONFIG["retrieval_rate"]
            retrievals = np.where(is_retrieved, rng.poisson(lam=2.5, size=n) + 1, 0)
            sentiment = np.where(is_retrieved, np.round(rng.uniform(-0.8, 0.95, size=n), 2), np.nan)
            age_days = rng.integers(1, 180, size=n)

            decisions = compute_ebbinghaus_decisions(
                topics, importance, depth, retrievals, sentiment, age_days
            )

            frames.append(
                pd.DataFrame(
                    {
                        "memory_id": [str(uuid.uuid4()) for _ in range(n)],
                        "topic_tag": topics,
                        "hardware_tier": params["hardware_tier"],
                        "interaction_depth": depth,
                        "initial_importance": importance,
                        "total_retrievals": retrievals,
                        "avg_sentiment": sentiment,
                        "cron_decision": decisions,
                    }
                )
            )

    final_df = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    final_df.to_csv(output_csv, index=False, na_rep="NULL")
    print(f"SUCCESS: Generated {len(final_df):,} Ebbinghaus topic-weighted rows -> {output_csv}")
    print("Class distribution:\n", final_df["cron_decision"].value_counts(normalize=True).round(4))


def generate_memories_postgres() -> None:
    """Inserts generated Ebbinghaus topic-weighted memories into PostgreSQL."""
    import psycopg2
    from psycopg2.extras import execute_values

    with open(os.path.join(_DIR, "pools", "topic_tags.json"), "r", encoding="utf-8") as f:
        topic_tags_pool = json.load(f)

    conn = psycopg2.connect(
        host=os.getenv("DB_HOST"),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASS"),
        port=os.getenv("DB_PORT"),
    )

    nodes_df = pd.read_sql("SELECT node_id, node_type, parent_node_id FROM nodes", conn)
    all_memories = []

    for _, node in nodes_df.iterrows():
        n = CONFIG["rows_per_node"]
        nt = node["node_type"]
        behavior = (
            "mobile"
            if nt in ["mobile", "earphone", "smartwatch"]
            else ("desktop" if nt in ["desktop", "microphone"] else "home_hub")
        )
        params = CONFIG["distributions"][behavior]
        depth = np.clip(rng.poisson(lam=params["interaction_depth_lam"], size=n), 1, 100)
        if behavior == "home_hub":
            importance = np.clip(rng.normal(params["importance_mu"], params["importance_sigma"], n), 0.0, 1.0).round(2)
        else:
            importance = np.clip(rng.beta(params["importance_a"], params["importance_b"], n), 0.0, 1.0).round(2)

        topics = rng.choice(topic_tags_pool, size=n)
        is_retrieved = rng.random(n) < CONFIG["retrieval_rate"]
        retrievals = np.where(is_retrieved, rng.poisson(lam=2.5, size=n) + 1, 0)
        sentiment = np.where(is_retrieved, np.round(rng.uniform(-0.8, 0.95, size=n), 2), np.nan)
        base_days = rng.integers(1, 180, size=n)
        hours = rng.integers(0, 24, size=n)
        created_at = pd.to_datetime("2026-01-01") + pd.to_timedelta(base_days, unit="D") + pd.to_timedelta(hours, unit="h")
        last_scored = created_at + pd.to_timedelta(rng.integers(0, 14, size=n), unit="D")
        age_days = 180 - base_days

        decisions = compute_ebbinghaus_decisions(topics, importance, depth, retrievals, sentiment, age_days)

        df = pd.DataFrame(
            {
                "memory_id": [str(uuid.uuid4()) for _ in range(n)],
                "node_id": node["node_id"],
                "parent_node_id": node["parent_node_id"],
                "topic_tag": topics,
                "interaction_depth": depth,
                "initial_importance": importance,
                "cron_decision": decisions,
                "created_at": created_at,
                "last_scored_at": last_scored,
            }
        )
        df["parent_node_id"] = df["parent_node_id"].replace({np.nan: None})
        all_memories.append(df)

    final_df = pd.concat(all_memories, ignore_index=True)
    cursor = conn.cursor()
    columns = list(final_df.columns)
    query = f"INSERT INTO memories ({','.join(columns)}) VALUES %s"
    data = final_df.where(pd.notnull(final_df), None).values.tolist()
    execute_values(cursor, query, data)
    conn.commit()
    print(f"SUCCESS: Generated {len(final_df)} rows in memories table.")
    cursor.close()
    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate C.O.R.E. cold-start memory dataset.")
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Write 30,000-row dataset directly to ../data/master_training_data.csv (offline mode)",
    )
    args = parser.parse_args()
    if args.csv:
        generate_offline_csv(os.path.join(_DIR, "..", "data", "master_training_data.csv"))
    else:
        generate_memories_postgres()
