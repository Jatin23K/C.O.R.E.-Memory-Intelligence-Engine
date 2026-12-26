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
    * `/schema/01_nodes.sql`: Hardware origin definitions and hierarchy constraints.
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
To ensure the system remains logically sound, all generation processes must satisfy the following validation contracts (reference `/validation/integrity_checks.sql`):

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
* **Baseline Accuracy**: 45.6% (Asymmetric Gate) vs. 59.5% (Standard Argmax).
* **Engineering Note**: This baseline confirms the pipeline is functional and establishes a "Control" state for Phase 5 experimentation. The 51% accuracy accurately reflects the intentional sparsity of the synthetic dataset, simulating real-world edge constraints where 90% of memories lack active retrieval logs. We chose to preserve business logic (false-negative aversion on edge nodes) rather than artificially inflate the data to chase vanity metrics. Reliance on `interaction_depth` and `initial_importance` as primary predictive signals was validated against the EDA correlation matrix.

* **Classification Report** (test set: 6,000 samples):

```
              precision    recall  f1-score   support

         BIN       0.63      0.58      0.60      2700
       DECAY       0.35      0.33      0.34      1855
        KEEP       0.51      0.61      0.56      1445

    accuracy                           0.51      6000
   macro avg       0.50      0.51      0.50      6000
weighted avg       0.51      0.51      0.51      6000
```

  * **KEEP** (F1: 0.56): Model correctly preserves high-value desktop/deep-work memories with solid recall (0.61).

* **Feature Importance Breakdown**:
  The Random Forest feature importances reflect our design choices. The core metadata features drive over 87% of the model's decisions, while individual topic tags represent the remaining minor variance:

  | Rank | Feature | Importance | Rationale |
  |---|---|---|---|
  | 1 | `initial_importance` | 52.69% | The primary weight assigned at memory creation. |
  | 2 | `interaction_depth` | 30.10% | Quantitative conversational turns (high engagement keeps memories). |
  | 3 | `hardware_tier` | 4.86% | Origin device capability constraints. |
  | 4 | `avg_sentiment` | 2.89% | Implicit user feedback loop (sparse signal). |
  | 5 | `total_retrievals` | 0.79% | Frequency of retrieval events. |
  | 6-24 | `topic_tag_*` | ~0.50% each | Fine-grain semantic decay adjustments per category. |

  ![Feature Importances](feature_importances.png)

---

### 6. Data Diagnostics & Signal Identification (EDA Notebook)

#### Objective
This notebook (`scripts/01_eda.ipynb`) serves as the diagnostic sandbox for the C.O.R.E. memory management dataset. It is explicitly decoupled from the production pipeline. The goal is to mathematically and visually interrogate the raw data to inform the rules engine for the automated preprocessing script (`preprocess.py`).

#### Key Diagnostic Operations
1. **Structural Integrity Check**: Identifying sparse features and quantifying null propagation — `avg_sentiment` is NULL for 27,000 / 30,000 rows (memories with no retrieval logs).
2. **Target Distribution Analysis**: Measuring class imbalances within `cron_decision` — BIN is ~2x more frequent than KEEP, justifying `calibrated posteriors + P(BIN) >= 0.70 asymmetric gate`.
3. **Predictive Signal Mapping (Correlation)**: `interaction_depth` (0.75) and `initial_importance` (0.58) confirmed as the strongest correlators with the target variable.
4. **Variance & Outlier Detection**: `interaction_depth` varies wildly across hardware tiers (Tier 1: ~15, Tier 3: ~4), justifying `StandardScaler` in preprocessing.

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

## Phase 5: Statistical Experimentation & Business Validation

### 1. The Financial Simulation (A/B Test)
To prove the business viability of the 45.6% asymmetric-gate accuracy (deliberately trading raw accuracy from 59.5% to slash KEEP->BIN purges from 29.8% to 3.8%), the model was subjected to a financial simulation pitting a "dumb" storage approach (Control) against the active ML classification engine (Intervention).

* **Simulation Parameters**: 
    * Test Set: 6,000 isolated memories.
    * Payload Size: 5MB per memory (simulating rich multimodal embeddings).
    * Storage Cost: Standard local edge node storage rate ($0.023/GB).
    * Compute Cost: Inference penalty factored per 1,000 predictions.
* **Simulation Results**:
    * Baseline Cost (Storage Only): $0.658035
    * Intervention Cost (Storage + Compute): $0.385222
    * **Net Impact**: **13.5% Safe Local Edge Storage Reclaimed / Cycle**. The storage savings generated by the model's `BIN` classifications heavily outweighed the compute overhead of running the inference engine.

### 2. Statistical Significance (Chi-Square Validation)
To ensure the 13.5% Safe Local Edge Storage Reclaimed / Cycle was driven by learned signals rather than dataset variance, the classification distributions were subjected to a Chi-Square Test of Independence.

* **Null Hypothesis ($H_0$)**: The engine's predictions are independent of the actual lifecycle states.
* **Chi-Square Statistic**: 1240.85
* **P-Value**: `6.75e-179`
* **Engineering Conclusion**: **STATISTICALLY SIGNIFICANT**. The p-value falls massively below the 0.05 threshold, invalidating the null hypothesis. The engine's classifications are driven by verifiable learned patterns. The simulated cost reduction is mathematically sound and safe for enterprise scale-up.