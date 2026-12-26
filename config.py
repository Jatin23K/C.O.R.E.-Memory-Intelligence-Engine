# ═══════════════════════════════════════════════════════════════════════════════
# WHAT: Parametric Behavioral Priors, Ebbinghaus Decay Rates & Hardware Config
# WHY:  Personal AI companion logs contain unredacted PII (GDPR/HIPAA), making
#       open-source production telemetry impossible before Phase 2 deployment.
#       This single-source-of-truth config defines physical device-tier priors
#       (Desktop deep sessions vs. Mobile shallow churn), topic-weighted
#       Ebbinghaus decay half-lives (health/family slow vs. nostalgia/chores
#       fast), and 90% retrieval sparsity (MNAR) imported by generate_memories.py.
# ═══════════════════════════════════════════════════════════════════════════════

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

# Active generation parameters imported by scripts/generate_memories.py
GENERATION_CONFIG = {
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
    "rows_per_node": 5000,      # 6 simulated nodes x 5,000 = 30,000 total memories
    "retrieval_rate": 0.10,     # 90% edge sparsity: only ~10% of memories are retrieved
    "ebbinghaus_thresholds": {
        "keep_min": 0.58,
        "decay_min": 0.34,
        "noise_std": 0.08,
    },
    "asymmetric_bin_threshold": 0.70,
}

BLUEPRINT = {
    "domain": "Distributed Personal Memory System (C.O.R.E.)",
    "business_goal": "Classify and stage low-value local edge memories for deletion under asymmetric cost (P(BIN) >= 0.70)",
    "scale": {
        "date_range": ("2026-01-01", "2026-07-01"),
        "n_nodes": 6,
        "n_memories": 30_000,
        "expected_retrieval_rate": 0.10,
    },
    "generation_order": [
        "nodes",
        "memories",
        "retrieval_logs",
    ],
    "constraints": [
        "retrieval_logs.retrieved_at MUST BE >= memories.created_at",
        "memories.last_scored_at MUST BE >= memories.created_at",
        "memories.initial_importance MUST BE BETWEEN 0.00 AND 1.00",
        "memories.interaction_depth MUST BE > 0",
        "All FKs (node_id, memory_id) MUST exist in parent tables",
    ],
}
