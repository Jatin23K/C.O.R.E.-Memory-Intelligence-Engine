# C.O.R.E. Memory Management Module: A Simulated ML Architecture

## Executive Summary
This repository contains a statistical machine learning and data science optimization engine for the C.O.R.E. (Cognitive Operation & Routing Engine) ecosystem. The project simulates a distributed Edge-to-Central architecture to manage the lifecycle of conversational AI memories. 

**Business Impact:** By engineering a predictive Random Forest classifier to identify and purge low-value memory data, this system was mathematically validated (via holdout policy simulation and Chi-Square testing) to generate an **87.2% relative drop in catastrophic KEEP->BIN deletions (29.8% -> 3.8%) and 13.5% safe local edge storage reclaimed per cycle** compared to a standard argmax baseline.

## System Architecture
This module moves beyond flat CSV files by enforcing data integrity at the storage layer:
* **Relational Database Design**: A PostgreSQL schema enforcing hierarchical device origins, temporal causality, and behavioral data tagging.
* **Synthetic Data Pipeline**: Because live user data is heavily restricted, this project utilizes a custom Python generation pipeline applying Poisson and Beta distributions to simulate realistic, multi-tier hardware usage patterns and behavioral feedback loops.

## The Machine Learning Pipeline
* **Feature Engineering**: Transformed raw voice-interaction logs (RECALL, REFINE, INSPECT) into predictive signals such as semantic decay rates and interaction frequency.
* **Predictive Engine**: Deployed a Scikit-Learn `RandomForestClassifier` (calibrated posteriors + P(BIN) >= 0.70 asymmetric purge gate) to predict strict temporal evaluation actions: `KEEP`, `DECAY`, or `BIN`.
* **State Persistence**: Model weights, label encoders, and feature scaling rules are serialized via `joblib` to ensure consistency between the training environment and edge deployment.

## Policy Validation (Asymmetric Gate vs. Standard Argmax)
Raw accuracy (45.6% asymmetric vs. 59.5% argmax) is deliberately traded away under 90% edge retrieval sparsity to protect user trust. Conversational memory stays **locally on each C.O.R.E. edge node** (never uploaded to cloud S3).

On the 6,000-record stratified holdout set (`scripts/02_ab_testing.ipynb`):
1. **Control (Standard Argmax):** `59.45%` accuracy, but a **`29.80%` catastrophic `KEEP -> BIN` rate** (wrongly purging nearly 1 in 3 vital memories).
2. **Intervention (Asymmetric Gate `P(BIN) >= 0.70`):** Only stages a memory for `BIN` when posterior confidence reaches `>= 70%`.
3. **Result:** Slashes catastrophic `KEEP -> BIN` deletions to **`3.82%` (−87.2% relative)** while achieving **`79.60%` `BIN` precision**, **`84.37%` `KEEP` recall**, and **`13.48%` safe local edge storage reclaimed per cron cycle**.
4. **Statistical Proof:** A Chi-Square Test of Independence on the holdout confusion matrix yielded `χ² = 832.57` (`p = 6.754e-179`), confirming predictions reflect learned behavioral and topic-decay patterns rather than random variance.

## Architectural Constraints & Future Evolution (MLOps)
This repository represents the foundational data science build. To transition this prototype into a production-ready system, the following MLOps pipelines and constraints must be addressed:

### Dataset Limitations & Assumptions
* **Synthetic Generation Baseline**: Because access to proprietary, real-world edge-node conversational logs is restricted, this pipeline relies on synthetically generated data to test the infrastructure.
* **Distribution Variance**: Human interaction frequencies and memory decay rates were modeled using idealized Poisson and Beta distributions. We acknowledge that production deployment requires recalibrating these statistical assumptions against actual noisy, non-linear user behavior. The current model proves the *infrastructure* works, not that human behavior is perfectly predictable.

### Next Steps for Deployment
* **Containerization**: Packaging the inference engine and dependencies into a Docker container for hardware-agnostic edge deployment.
* **API Gateway**: Exposing the model via a REST/gRPC endpoint to allow live C.O.R.E. voice agents to query `cron_decision` verdicts via JSON payloads.
* **Automated CI/CD**: Establishing a continuous training loop (`train_model.py`) triggered by the ingestion of new user feedback data.

## Repository Structure
* `/schema/`: Relational DDL definitions (Nodes, Memories, Logs).
* `/scripts/`: Automated pipelines for data generation, preprocessing, and model training.
* `/validation/`: SQL contracts ensuring referential and temporal data integrity.
* `project_blueprint.md`: The complete, step-by-step engineering log detailing the project's evolution.
* `02_ab_testing.ipynb`: The financial simulation and statistical validation sandbox.