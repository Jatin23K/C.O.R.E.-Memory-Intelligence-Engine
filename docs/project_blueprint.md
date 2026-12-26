# C.O.R.E. Memory Management Module - Project Blueprint

## Phase 1: System Architecture & Data Science Strategy

### 1. Project Identity
* **Name**: C.O.R.E. (Cognitive Operation & Routing Engine) Memory Management Module.
* **System Context**: A dedicated component of the larger C.O.R.E. ecosystem, responsible for the ingestion, validation, and lifecycle management of persistent user memories.
* **Mission Statement**: To architect a voice-centric, long-term memory system that evolves with the user, transitioning from a reactive assistant to a resonant digital companion through predictive modeling and statistical behavioral analytics.
* **Foundational Philosophy**: Unlike transient chatbots that treat every query as a blank slate, this module implements a persistent memory lifecycle where every interaction is logged, structurally validated, and transformed into engineered features to train a high-performance Inference Engine.

### 2. Data Science & Statistical Modeling Objectives
This system is designed specifically to execute four core data science workflows:
1. **Synthetic Behavioral Simulation**: Utilizing probability distributions (Poisson for interaction depth, Beta/Normal for initial importance) to generate a mathematically sound, 30,000+ row dataset that accurately mimics distinct hardware usage signatures (e.g., Mobile vs. Desktop).
2. **Feature Engineering**: Transforming raw retrieval logs and hardware metadata into predictive signals, such as Retrieval Frequency, Semantic Decay Rates ($\lambda_{tag}$), and Edge-to-Central interaction lag.
3. **Predictive Modeling**: Training a classification algorithm (via Scikit-Learn) to predict the `cron_decision` (KEEP, DECAY, BIN) by analyzing the user's implicit feedback loop and temporal engagement patterns.
4. **Statistical Experimentation (A/B Testing)**: Designing simulated interventions (e.g., forcing cloud-compute over local-compute) and executing statistical tests (Chi-Square) to prove the business value of algorithmic updates on memory retention.

### 3. The Memory Lifecycle (Workflow)
* **Capture (Node Layer)**: Raw interaction data is ingested through hardware-specific nodes, establishing the "contextual origin" of each experience.
* **Encoding (Memory Layer)**: Experience data is transformed into structured memories. We apply importance weighting—using statistical distributions to simulate behavioral variance—to determine the initial memory lifecycle.
* **Retrieval & Resonance (Log Layer)**: The system surfaces memories based on context. This layer records the "User Feedback Loop" using specialized voice-centric interaction types (RECALL, REFINE, INSPECT) and sentiment scoring to enable the model to learn user preferences over time.

### 4. Distributed Data Flow (Edge to Central)
Data synchronization from Edge Nodes to the Central Mac mini Server is strictly event-driven and time-gated to optimize GPU compute resources:
* **Event-Driven (The Dirty Bit)**: When a local memory is accessed, its `is_dirty` flag is set to TRUE. The Central server ingests these "dirty" memories, recalculates their resonance based on the fresh interaction (rescuing it from a BIN state if applicable), and resets the flag to FALSE.
* **Temporal Decay Cycle (Unretrieved Data)**: For active memories that are not retrieved (`is_dirty` remains FALSE), the system enforces a strict temporal evaluation schedule:
  * **Day 7**: The Edge node pushes the untouched memory to the Central server for baseline ML classification.
  * **Day 30, 60, 90+ (Cron Rescoring)**: Central executes a scheduled batch evaluation. **Note:** Memories with a `cron_decision` of 'BIN' are explicitly excluded from this batch to preserve compute resources.
  * **Semantic Decay Rate**: The Inference Engine applies a logarithmic time-decay penalty governed by the memory's `topic_tag`. The degraded score is calculated using $S(t) = S_0 \cdot e^{-\lambda_{tag} t}$, where $\lambda_{tag}$ ensures critical contexts (e.g., 'family') degrade at a significantly slower rate than transient ones (e.g., 'nostalgia').
  * **The Sovereign Deletion Constraint & Quota**: Once a memory degrades past the minimum threshold, it is staged in the BIN. The Central system lacks hard-deletion authority. To prevent infinite database bloat, the Edge node enforces a strict local storage quota on binned data. When the BIN capacity is reached, C.O.R.E. initiates a UX Ultimatum: new memory ingestion is halted, and the user is alerted to manually authorize hard deletion.

### 5. Design Principles
* **Structural Integrity as a Baseline**: The engine enforces logic at the storage layer—including referential integrity, temporal sequencing, and strict data typing—to ensure the ML model trains on data devoid of logical contradictions.
* **Voice-First Interaction**: System design prioritizes conversational patterns (Recall/Refine/Inspect) over traditional CRUD metaphors (View/Edit/Delete).
* **Resilience via Sanitization**: The architecture includes a programmatic noise filter situated between the database and the inference engine, ensuring robust handling of imperfect or real-world data anomalies during model inference.


## Phase 2: Database Schema Specification

This module defines the relational foundation for the C.O.R.E. memory repository, designed to enforce data integrity at the storage layer and shield the Inference Engine from invalid or chronologically impossible data.

### 1. Database Schema Overview
* **Technical Stack**: PostgreSQL 18.
* **Schema Contracts**: All DDL and constraint logic are modularized for reproducibility. See the `/schema/` directory for implementation details:
    * `/schema/01_node.sql`: Hardware origin definitions and hierarchy constraints.
    * `/schema/02_memories.sql`: Persistent memory storage and lifecycle tagging.
    * `/schema/03_retrieval_logs.sql`: Behavioral feedback loop and sentiment tracking.

### 2. Design Dictionary

#### Nodes Table (`nodes`)
* **Purpose**: Acts as the hardware origin layer, defining the hierarchical relationship between primary devices (Parents) and attached accessories (Peripherals).
* **Data Dictionary**:
    * **node_role**: Parent devices (compute/storage) vs. Peripheral devices (sensory input).
    * **hardware_tier**: Defines computational capability (Tier 1: High; Tier 2: Standard; Tier 3: Restricted).

#### Memories Table (`memories`)
* **Purpose**: The central storage repository for persistent user experiences and the primary target for ML classification.
* **Data Dictionary**:
    * **topic_tag**: Thematic categorization (e.g., 'finance', 'nostalgia').
    * **interaction_depth**: Conversational turns quantifying engagement.
    * **initial_importance**: Float [0.0 to 1.0] weighting semantic density.
    * **is_dirty**: Flag for synthetic noise injection in training.
    * **cron_decision**: Lifecycle classification (KEEP, DECAY, BIN).

#### Retrieval Logs Table (`retrieval_logs`)
* **Purpose**: Captures the behavioral feedback loop for the Inference Engine.
* **Data Dictionary**:
    * **interaction_type**: Voice access context (RECALL, REFINE, INSPECT).
    * **feedback_score**: Normalized float [-1.0 to 1.0] representing sentiment resonance.

### 3. Data Integrity & Validation Suite
To ensure the system remains logically sound, all generation processes must satisfy the following validation contracts (reference `/validation/integrity_check.sql`):

* **Temporal Causality**: Log timestamps cannot precede memory creation timestamps.
* **Referential Integrity**: Every log entry must be anchored to a valid `memory_id` and `node_id`.
* **Behavioral Fidelity**: Statistical variance in `initial_importance` must align with the `hardware_tier` defined in `nodes`.

### 4. Implementation Log
* **Status**: Schema deployed and validated.
* **Validation Results**: 
    * Temporal Causality: `0` violations.
    * Referential Integrity: `0` orphans.
    * Dataset Scale: 30,000 memory records; 3,000 log records.


## Phase 3: Data Lifecycle & Generation

This module details the orchestration of the synthetic data pipeline and the validation protocols that ensure the ecosystem maintains behavioral fidelity and structural integrity.

### 1. Generation Methodology
* **Orchestration**: The pipeline utilizes Python-based automation (`/scripts/`) to populate the relational database. 
* **Statistical Fidelity**: Generation utilizes specific probability distributions to mirror real-world hardware usage patterns:
    * **Poisson Distribution**: Used to simulate interaction frequency across device types (higher frequency for 'mobile'/'desktop', lower for 'sensors').
    * **Beta Distribution**: Used to weight `initial_importance`, ensuring a realistic distribution of memory impact.
* **Pipeline Artifacts**: All generation scripts are modularized to allow for repeatable experimentation and noise injection testing.

### 2. Validation & Quality Assurance
The system employs a multi-tier automated validation suite (see `/validation/`) to guarantee the dataset remains analytically sound for machine learning:
* **Structural Validation**: Ensures all foreign key relationships (Nodes ↔ Memories ↔ Logs) are intact.
* **Temporal Consistency**: Automated checks enforce the "No Time Travel" rule (Retrieval logs cannot exist before the corresponding memory).
* **Behavioral Distribution Check**: Statistical validation confirms that generated importance scores vary logically across `hardware_tier` (e.g., Tier 1 hardware consistently logs higher-complexity interaction depths).

### 3. Implementation Log
* **Status**: Pipeline validated and fully operational.
* **Dataset Metrics**:
    * **Nodes**: 6 records (3 Parents, 3 Peripherals).
    * **Memories**: 30,000 records.
    * **Retrieval Logs**: 3,000 records (10% sampling rate).
* **Validation Artifacts**: Exported datasets (CSV) stored for subsequent Phase 4 analysis:
    * `/data/core_nodes.csv`
    * `/data/core_memories.csv`
    * `/data/core_retrieval_logs.csv`


## Phase 4: Feature Engineering & Predictive Modeling

### 1. Feature Engineering Objective
Transform the raw relational dataset into a high-dimensional feature space suitable for supervised learning.

### 2. The Master Training Dataset
* **Query**: A SQL transformation joining hardware tier, memory metadata, and aggregated log behavior.
* **Feature Set** (derived from `master_training_data.csv` after preprocessing):
    * `hardware_tier`: Computational capability of the origin device (1=Desktop, 2=Mobile, 3=Peripheral).
    * `interaction_depth`: Conversational turn count per memory session.
    * `initial_importance`: Float [0.0–1.0] weighting semantic density at creation time.
    * `total_retrievals`: Aggregate retrieval event count from the behavioral log join.
    * `avg_sentiment`: Mean feedback score from retrieval interactions (imputed `0.0` for unretrieved memories — ~90% of dataset).
    * `topic_tag_*`: One-hot encoded topic classifications via `pd.get_dummies` (e.g., `topic_tag_finance`, `topic_tag_nostalgia`).

### 3. Predictive Modeling Objective
* **Target Variable**: `cron_decision` (Categorical: KEEP, DECAY, BIN).
* **Model Type**: Random Forest Classifier (chosen for inherent feature importance interpretability).
* **Evaluation Metrics**: F1-Score, Precision/Recall, and Confusion Matrix.

### 4. Implementation Pipeline & Artifacts
The following pipeline transforms raw behavioral data into a validated inference engine, ensuring consistency between training environments and edge deployment.

* **Pipeline Structure**: 
    * `/scripts/preprocess.py`: Handles imputation of missing sentiment logs, categorical encoding of topic tags, and feature normalization using `StandardScaler` to address hardware variance.
    * `/scripts/train_model.py`: Executes the training loop using a `RandomForestClassifier` configured with `calibrated posteriors + P(BIN) >= 0.70 asymmetric gate` to mitigate the inherent skew toward 'BIN' decisions.
* **Production Artifacts**: The pipeline generates three core serialized objects via `joblib`:
    * `processed_data.pkl`: The sanitized, split training/testing matrices.
    * `scaler.pkl`: The exact transformation rules applied to training data, critical for inference consistency.
    * `label_encoder.pkl`: Mapping dictionary for categorical target labels.
    * `core_rf_model.pkl`: The finalized predictive engine.

### 5. Performance Baseline & Classification Report
* **Holdout Performance (`N = 6,000`):**
  * **Standard Argmax:** `59.45%` Accuracy | `0.4736` Macro F1 | **`29.80%` Catastrophic `KEEP → BIN` Rate** (unsafe).
  * **Asymmetric Purge Gate (`P(BIN) >= 0.70`):** `45.55%` Accuracy | `0.3923` Macro F1 | **`3.82%` Catastrophic `KEEP → BIN` Rate** (`−87.2%` relative drop), **`79.60%` `BIN` Precision**, **`84.37%` `KEEP` Recall**, and **`13.48%` local edge storage reclaimed per cycle**.
* **Engineering Note:** Raw accuracy intentionally drops from `59.5%` to `45.6%` when enforcing `P(BIN) >= 0.70`. Under 90% retrieval sparsity, standard argmax aggressively deletes borderline memories (`29.8%` catastrophic `KEEP → BIN`). Requiring high posterior certainty before staging a purge protects user trust while still safely reclaiming `13.5%` of local edge storage per cycle.

* **Classification Report — Asymmetric Gate (`P(BIN) >= 0.70`, test set: 6,000 samples):**

```
              precision    recall  f1-score   support

         BIN       0.80      0.27      0.40      2384
       DECAY       0.22      0.16      0.19      1415
        KEEP       0.45      0.84      0.58      2201

    accuracy                           0.46      6000
   macro avg       0.49      0.43      0.39      6000
weighted avg       0.53      0.46      0.42      6000
```

  * **KEEP** (Recall: `0.84`, F1: `0.58`): Model preserves `84.4%` of critical anchor memories (`health`, `family`, `finance`, high-importance sessions).
  * **BIN** (Precision: `0.80`): When the gate authorizes a purge, `79.6%` are true `BIN` memories and only `3.8%` of true `KEEP` memories are falsely purged.

* **Top-10 Learned Feature Importances (Matches `docs/feature_importances.png`):**

  | Rank | Feature | Importance | Rationale |
  |---|---|---|---|
  | 1 | `initial_importance` | 23.33% | Primary semantic weight assigned at memory creation. |
  | 2 | `total_retrievals` | 13.14% | Strongest reinforcement signal when present (~10% non-zero). |
  | 3 | `interaction_depth` | 10.74% | Conversational turn count (sustained engagement protects memories). |
  | 4 | `topic_tag_family` | 8.44% | Low Ebbinghaus decay ($\lambda = 0.15$) anchor domain. |
  | 5 | `topic_tag_health` | 8.24% | Low Ebbinghaus decay ($\lambda = 0.15$) anchor domain. |
  | 6 | `hardware_tier` | 6.99% | Origin device tier behavioral prior (Desktop vs. Mobile vs. Home Hub). |
  | 7 | `avg_sentiment` | 6.06% | Sparse emotional intensity signal (imputed `0.0` when unretrieved). |
  | 8 | `topic_tag_finance` | 4.17% | Low Ebbinghaus decay ($\lambda = 0.20$) anchor domain. |
  | 9 | `topic_tag_chores` | 3.96% | High Ebbinghaus decay ($\lambda = 0.90$) fast-eviction domain. |
  | 10 | `topic_tag_nostalgia` | 3.31% | High Ebbinghaus decay ($\lambda = 0.80$) fast-eviction domain. |

  ![Feature Importances](feature_importances.png)

---

### 6. Data Diagnostics & Signal Identification (EDA Notebook)

#### Objective
This notebook (`scripts/01_eda.ipynb`) serves as the diagnostic sandbox for the C.O.R.E. memory management dataset. It is explicitly decoupled from the production pipeline. The goal is to verify sparsity, class distribution, and topic-weighted Ebbinghaus retention rates before preprocessing (`preprocess.py`).

#### Key Diagnostic Operations
1. **Structural Integrity Check**: Confirms 90.13% retrieval sparsity (`total_retrievals == 0` and `avg_sentiment` is `NULL` for ~27,039 / 30,000 rows).
2. **Target Distribution Analysis**: `BIN` (`39.74%`), `KEEP` (`36.68%`), `DECAY` (`23.58%`). The `P(BIN) >= 0.70` gate is driven by **asymmetric misclassification cost** ($C_{\text{FP delete}} \gg C_{\text{FN retain}}$), not class imbalance.
3. **Topic-Weighted Retention Check**: Verifies slow-decay anchor domains retain highest `KEEP` rates (`family` `72.96%`, `health` `72.75%`, `finance` `57.99%`) while fast-decay domains have the lowest (`nostalgia` `15.16%`, `chores` `16.05%`, `venting` `16.83%`).
4. **Variance & Scaling**: `interaction_depth` spans different Poisson scales across hardware tiers (Desktop $\lambda=15$, Home Hub $\lambda=5$, Mobile $\lambda=2.5$), normalized via leak-free `StandardScaler` fit strictly on `X_train`.

#### Inputs & Outputs
* **Input**: Raw relational extraction (`master_training_data.csv`).
* **Output**: Analytical insights only. No production artifacts or models are generated in this environment.

### 7. Master Training Data Specification (SQL View)

The `master_training_data` table is the formal training foundation derived from the relational ecosystem. It is materialized via the following transformation pipeline:

```sql
CREATE OR REPLACE VIEW master_training_data AS
SELECT 
    m.memory_id,
    m.topic_tag,
    n.hardware_tier,
    m.interaction_depth,
    m.initial_importance,
    -- Aggregated behavioral features
    COUNT(rl.log_id) AS total_retrievals,
    AVG(rl.feedback_score) AS avg_sentiment,
    -- Target Variable
    m.cron_decision
FROM memories m
JOIN nodes n ON m.node_id = n.node_id
LEFT JOIN retrieval_logs rl ON m.memory_id = rl.memory_id
GROUP BY 
    m.memory_id, 
    m.topic_tag, 
    n.hardware_tier, 
    m.interaction_depth, 
    m.initial_importance, 
    m.cron_decision;
```

## Phase 5: Asymmetric Policy Validation & Statistical Significance

### 1. Local Edge Storage Reclamation vs. Catastrophic Purge Risk
Conversational memory stays **locally on each C.O.R.E. edge node** (no cloud S3 uploads). Rather than optimizing for raw accuracy or cloud-storage pricing, `scripts/02_ab_testing.ipynb` evaluates the real operational trade-off on the 6,000-record stratified holdout set:

* **Control (Standard Argmax):** `59.45%` accuracy, but **`29.80%` catastrophic `KEEP → BIN` error rate** (unacceptable trust violation).
* **Intervention (Asymmetric Gate `P(BIN) >= 0.70`):**
  * **Catastrophic `KEEP → BIN` Rate:** **`3.82%`** (**`−87.2%` relative reduction** vs. argmax).
  * **Safe Purge (`BIN`) Precision:** **`79.60%`**.
  * **Critical Memory (`KEEP`) Recall:** **`84.37%`**.
  * **Local Edge Storage Reclaimed:** **`13.48%` per cron cycle** (safe, high-confidence local disk reclamation without breaking user trust).

### 2. Statistical Significance (Chi-Square Validation)
To verify that the asymmetric gate's predictions reflect genuine learned behavioral patterns rather than random noise under 90% sparsity, the holdout confusion matrix was tested with a Pearson Chi-Square Test of Independence:

* **Null Hypothesis ($H_0$):** Predicted lifecycle classes are independent of ground-truth lifecycle states.
* **Chi-Square Statistic:** `832.57`
* **P-Value:** `6.754e-179`
* **Engineering Conclusion:** **STATISTICALLY SIGNIFICANT** ($p \ll 0.001$). Reject $H_0$ — classifications reflect learned Ebbinghaus topic, importance, depth, and retrieval structure.