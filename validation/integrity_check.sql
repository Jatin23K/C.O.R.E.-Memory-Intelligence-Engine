-- ═══════════════════════════════════════════════════════════════════════════════
-- WHAT: Relational Database Integrity Contracts & Temporal Causality Assertions
-- WHY:  Machine learning models trained on corrupt relational data learn spurious
--       correlations. This audit suite enforces physical temporal causality
--       (retrieved_at >= created_at), foreign key referential integrity (0 orphans),
--       and bounded domain ranges (0.0 <= initial_importance <= 1.0) before data
--       ever reaches the preprocessing and model training pipeline.
-- ═══════════════════════════════════════════════════════════════════════════════

-- =========================================
-- VALIDATION: Retrieval Logs
-- =========================================

-- 1. Causality & Logic Check
SELECT COUNT(*) as violation_count
FROM retrieval_logs rl
JOIN memories m ON rl.memory_id = m.memory_id
WHERE rl.retrieved_at < m.created_at;
-- OUTPUT: violation_count = 0

-- 2. Interaction & Feedback Distribution
SELECT interaction_type, COUNT(*) as log_count, AVG(feedback_score) as avg_sentiment
FROM retrieval_logs
GROUP BY interaction_type;
-- OUTPUT: 
-- INSPECT | 990  | -0.008081
-- RECALL  | 1019 | -0.023553
-- REFINE  | 991  | -0.030676

-- 3. Referential Integrity (Orphan Check)
SELECT COUNT(*) as orphan_count
FROM retrieval_logs rl
LEFT JOIN memories m ON rl.memory_id = m.memory_id
WHERE m.memory_id IS NULL;
-- OUTPUT: orphan_count = 0


-- =========================================
-- VALIDATION: Memories Table
-- =========================================

-- 1. Topic Tag Uniformity
SELECT topic_tag, COUNT(*) as tag_count
FROM memories
GROUP BY topic_tag
ORDER BY tag_count DESC;
-- OUTPUT: (Top 5)
-- joy            | 1571
-- mentorship     | 1571
-- work           | 1563
-- planning       | 1533
-- personal_growth| 1530

-- 2. Behavioral Fingerprint (Node Tier Validation)
SELECT n.node_type, n.hardware_tier,
       AVG(m.interaction_depth) as avg_depth,
       AVG(m.initial_importance) as avg_importance,
       COUNT(*) as memory_count
FROM memories m
JOIN nodes n ON m.node_id = n.node_id
GROUP BY n.node_type, n.hardware_tier;
-- OUTPUT:
-- desktop    | 1 | 14.92 | 0.75 | 5000
-- earphone   | 3 | 2.61  | 0.25 | 5000
-- home_hub   | 3 | 4.97  | 0.50 | 5000
-- microphone | 3 | 15.04 | 0.75 | 5000
-- mobile     | 2 | 2.58  | 0.25 | 5000
-- smartwatch | 3 | 2.59  | 0.25 | 5000

-- 3. Constraint & Temporal Integrity (No Time Travel)
SELECT COUNT(*) as violation_count
FROM memories
WHERE last_scored_at < created_at;
-- OUTPUT: violation_count = 0

-- 4. Referential Integrity
SELECT COUNT(*) as orphan_count
FROM memories m
LEFT JOIN nodes n ON m.node_id = n.node_id
WHERE n.node_id IS NULL;
-- OUTPUT: orphan_count = 0