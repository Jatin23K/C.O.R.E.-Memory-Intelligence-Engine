# C.O.R.E. Memory Management Module — Phase 2 Cold-Start ML Simulation

## Executive Problem & Engineering Solution

* **The Problem It Targets:** Local Edge Memory Bloat vs. Trust-Breaking Deletion.
  * **The Reality:** In C.O.R.E., conversational memory stays **locally on each edge node** (only lightweight metadata syncs to the Central Node; shared factual knowledge lives separately in A.X.I.O.M.). Storing every routine greeting indefinitely bloats edge storage and degrades retrieval, while prematurely deleting an important personal memory (health, family, finance) destroys user trust.
  * **The Architectural Solution:** Modeled cold-start memory retention using **topic-weighted Ebbinghaus forgetting curves** ($R(t) = e^{-\lambda_{\text{topic}} \cdot \Delta t / S}$) across 30,000 simulated records under **90% retrieval sparsity**, paired with a leak-free Random Forest classifier and an **asymmetric high-confidence purge gate (`P(BIN) >= 0.70`)**.
  * **Verified Cold-Start Simulation Results:** Applying the asymmetric purge gate cuts catastrophic **`KEEP → BIN` deletions by 87% relative** (from **`29.8%` down to `3.8%`** vs. standard argmax), achieving **`79.6%` `BIN` precision**, **`84.4%` `KEEP` recall**, and **`13.5%` safe local edge storage reclaimed** per cron cycle.

> **Simulation Boundary:** Because C.O.R.E. Memory Management activates in **Phase 2** and live personal chats cannot be harvested pre-deployment, this project uses a reproducible synthetic cold-start generator (`generate_memories.py`) to validate the relational schema, leak-free preprocessing, and asymmetric decision policy prior to live edge deployment.

---

## How to Run (1-Command Offline Reproduction)

```bash
pip install -r requirements.txt

# 1. Generate 30,000 Ebbinghaus topic-weighted cold-start records (CSV offline mode)
python scripts/generate_memories.py --csv

# 2. Leak-free preprocessing (stratified 80/20 split BEFORE StandardScaler)
python scripts/preprocess.py

# 3. Train Random Forest + evaluate Standard Argmax vs. Asymmetric Purge Gate
python scripts/train_model.py
```

*(For PostgreSQL schema setup, run `schema/01_node.sql`, `02_memories.sql`, `03_retrieval_logs.sql`, and `generate_memories.py` without `--csv`.)*

---

## Domain Architecture: Local Conversational Memory vs. A.X.I.O.M.

* **Per-Node Local Storage:** Every C.O.R.E. node (Mobile, Desktop, Home Hub) stores its own conversational memory locally. Raw conversation payloads are **never** uploaded to AWS S3 or shared globally; only lightweight lifecycle metadata (`topic_tag`, `hardware_tier`, `interaction_depth`, `initial_importance`, `total_retrievals`, `avg_sentiment`) is evaluated.
* **Topic-Weighted Ebbinghaus Decay (`generate_memories.py`):** Different topics decay at different rates ($\lambda_{\text{topic}}$):
  * **Low $\lambda$ (slow decay):** `health` (0.15), `family` (0.15), `finance` (0.20), `work` (0.25)
  * **High $\lambda$ (fast decay):** `venting` (0.75), `nostalgia` (0.80), `chores` (0.90)
* **90% Edge Sparsity:** Only ~10% of memories are ever explicitly retrieved; the remaining 90% have `avg_sentiment = NULL` (imputed as `0.0` neutral) so the classifier must rely on importance, interaction depth, hardware tier, and topic tag.

---

## Verified Holdout Evaluation (N = 6,000 Test Records)

**Positive class = `BIN` (purge):**
* **False Positive (`KEEP → BIN`):** Wrongly deleting a critical memory (catastrophic trust loss).
* **False Negative (`BIN → KEEP/DECAY`):** Keeping low-value clutter (negligible local disk cost).

| Policy | Holdout Accuracy | Macro F1 | Catastrophic `KEEP → BIN` Rate | `BIN` Precision | `KEEP` Recall | Local Storage Reclaimed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard Argmax | 59.5% | 0.474 | **29.8%** (unsafe) | — | — | — |
| **Asymmetric Gate (`P(BIN) ≥ 0.70`)** | 45.6% | 0.392 | **3.8%** *(−87% relative)* | **79.6%** | **84.4%** | **13.5% / cycle** |

* **Why Accuracy Drops Deliberately:** Standard argmax achieves higher raw accuracy (59.5%) by aggressively deleting borderline memories—causing a `29.8%` catastrophic `KEEP → BIN` rate. Enforcing `P(BIN) >= 0.70` intentionally trades raw accuracy to slash catastrophic purges down to `3.8%` while keeping `84.4%` of vital memories intact.
* **Top Learned Feature Importances:** `initial_importance` (0.233), `total_retrievals` (0.131), `interaction_depth` (0.107), `topic_tag_family` (0.084), `topic_tag_health` (0.082), `hardware_tier` (0.070), `avg_sentiment` (0.061), `topic_tag_finance` (0.042), `topic_tag_chores` (0.040), `topic_tag_nostalgia` (0.033).
* **Chi-Square Sanity Check:** $\chi^2 = 832.57$, $p = 6.75 \times 10^{-179}$.

![Feature Importances](./docs/feature_importances.png)

---

## Repository Structure
```
5. C.O.R.E_Memory_Management/
├── schema/               # PostgreSQL DDL (nodes, memories, retrieval_logs)
├── scripts/              # Ebbinghaus generator, leak-free preprocess, asymmetric RF trainer, CLI predict
├── data/                 # Generated 30,000-row cold-start dataset
├── validation/           # SQL integrity contracts (temporal & referential checks)
├── docs/                 # Project blueprint and updated feature_importances.png
├── config.py             # Distribution & database config
└── requirements.txt      # Python dependencies
```
