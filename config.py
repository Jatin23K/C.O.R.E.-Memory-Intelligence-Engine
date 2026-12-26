# ═══════════════════════════════════════════════════════════════════════════════
# WHAT: Parametric Behavioral Priors & Hardware Distribution Blueprint
# WHY:  Personal AI companion logs contain unredacted PII (GDPR/HIPAA compliance),
#       making open-source production telemetry impossible. Instead of arbitrary
#       synthetic data, this configuration models physical device-level physics:
#       - Mobile Tier: High interaction churn, shallow contexts (Poisson λ=2.5),
#         ephemeral Beta importance (α=2, β=6).
#       - Desktop Tier: Deep sustained technical sessions (Poisson λ=15.0),
#         long-lived reference Beta importance (α=6, β=2).
#       - 90% Signal Missingness (MNAR): 150k logs over 50k memories, forcing the
#         downstream ML classifier to learn eviction under severe real-world sparsity.
# ═══════════════════════════════════════════════════════════════════════════════

BLUEPRINT = {
    # ─── DOMAIN ──────────────────────────────────────────────────────────
    'domain': 'Distributed Personal Memory System (C.O.R.E.)',
    'business_goal': 'Classify and purge digital memories locally based on device behavioral signatures',

    # ─── SCALE ───────────────────────────────────────────────────────────
    'scale': {
        'date_range': ('2026-01-01', '2026-07-01'), # 6 months of data
        'n_memories': 50_000, 
        'n_retrieval_logs': 150_000, 
    },

    # ─── GENERATION ORDER ────────────────────────────────────────────────
    # Parent tables must be generated before child tables[cite: 1].
    'generation_order': [
        'nodes',           # Already generated (No FKs)
        'memories',        # Requires nodes (node_id, parent_node_id)
        'retrieval_logs'   # Requires memories (memory_id) and nodes (node_id)
    ],

    # ─── BEHAVIORAL DISTRIBUTIONS (The ML Signal) ────────────────────────
    # This is what your model actually learns. You must condition generation on node_type.
    'distributions': {
        'mobile': {
            # High churn, low importance, frequent shallow interactions
            'interaction_depth': {'dist': 'poisson', 'lam': 2.5}, 
            'initial_importance': {'dist': 'beta', 'a': 2, 'b': 6}, # Skews heavily toward 0.0 - 0.3
            'cron_decision_weights': {'BIN': 0.70, 'DECAY': 0.25, 'KEEP': 0.05}
        },
        'desktop': {
            # Deep work, high importance, long interactions
            'interaction_depth': {'dist': 'poisson', 'lam': 15.0}, 
            'initial_importance': {'dist': 'beta', 'a': 6, 'b': 2}, # Skews heavily toward 0.7 - 1.0
            'cron_decision_weights': {'BIN': 0.10, 'DECAY': 0.30, 'KEEP': 0.60}
        },
        'home_hub': {
            # Routine, cyclical, medium importance
            'interaction_depth': {'dist': 'poisson', 'lam': 5.0},
            'initial_importance': {'dist': 'normal', 'mu': 0.5, 'sigma': 0.1}, # Centered exactly at 0.5
            'cron_decision_weights': {'BIN': 0.40, 'DECAY': 0.50, 'KEEP': 0.10}
        }
    },

    # ─── STRUCTURAL CONSTRAINTS ──────────────────────────────────────────
    # Constraint violations must be exactly 0%[cite: 1].
    'constraints': [
        "retrieval_logs.retrieved_at MUST BE > memories.created_at",
        "memories.last_scored_at MUST BE >= memories.created_at",
        "memories.initial_importance MUST BE BETWEEN 0.00 AND 1.00",
        "memories.interaction_depth MUST BE > 0",
        "All FKs (node_id, memory_id) MUST exist in parent tables"
    ],

    # ─── TIME PATTERNS ───────────────────────────────────────────────────
    # Timestamps must match the domain's daily rhythm[cite: 1].
    'time_patterns': {
        'desktop_active_hours': '09:00 - 18:00 (Weekdays only)',
        'mobile_active_hours': '07:00 - 23:30 (Everyday, peaking at 20:00)',
        'home_hub_active_hours': '07:00 - 09:00 AND 18:00 - 22:00'
    },

    # ─── SCENARIOS (For ML Validation) ───────────────────────────────────
    # If your dataset has no scenarios, every analytical question produces a boring answer[cite: 1].
    'scenarios': [
        {
            'name': 'Doomscrolling Anomaly',
            'scope': 'Mobile node generates 100+ low-importance memories in 2 hours',
            'effect': 'Initial importance < 0.1, interaction depth = 1, decision = BIN',
            'detection': 'Model should classify all these rapidly as BIN with high confidence'
        },
        {
            'name': 'Deep Research Phase',
            'scope': 'Desktop node spans 4 hours of linked retrievals on same topic',
            'effect': 'Interaction depth > 40, decision = KEEP',
            'detection': 'Model should flag these interconnected logs for permanent KEEP'
        }
    ]
}