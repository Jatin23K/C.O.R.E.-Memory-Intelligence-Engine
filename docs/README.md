# C.O.R.E. Memory Management Module: A Simulated ML Architecture

## Executive Summary
This repository contains a statistical machine learning and data science optimization engine for the C.O.R.E. (Cognitive Operation & Routing Engine) ecosystem. The project simulates a distributed Edge-to-Central architecture to manage the lifecycle of conversational AI memories. 

**Business Impact:** By engineering a predictive Random Forest classifier to identify and purge low-value memory data, this system was mathematically validated (via A/B financial simulation and Chi-Square testing) to generate a **87% relative drop in catastrophic KEEP->BIN deletions (29.8% -> 3.8%) and 13.5% safe local edge storage reclaimed per cycle** compared to a baseline standard-retention model.

## System Architecture
This module moves beyond flat CSV files by enforcing data integrity at the storage layer:
* **Relational Database Design**: A PostgreSQL schema enforcing hierarchical device origins, temporal causality, and behavioral data tagging.
* **Synthetic Data Pipeline**: Because live user data is heavily restricted, this project utilizes a custom Python generation pipeline applying Poisson and Beta distributions to simulate realistic, multi-tier hardware usage patterns and behavioral feedback loops.

## The Machine Learning Pipeline
* **Feature Engineering**: Transformed raw voice-interaction logs (RECALL, REFINE, INSPECT) into predictive signals such as semantic decay rates and interaction frequency.
* **Predictive Engine**: Deployed a Scikit-Learn `RandomForestClassifier` (calibrated posteriors + P(BIN) >= 0.70 asymmetric purge gate) to predict strict temporal evaluation actions: `KEEP`, `DECAY`, or `BIN`.
* **State Persistence**: Model weights, label encoders, and feature scaling rules are serialized via `joblib` to ensure consistency between the training environment and edge deployment.

## Business Validation (A/B Testing)
A model is only as good as the capital it saves. The baseline accuracy of the engine (45.6% asymmetric vs. 59.5% argmax) was intentionally handicapped by simulating real-world edge data sparsity (where ~90% of memories lack retrieval logs). 

To prove viability, the engine was subjected to a financial simulation:
1. **Control**: Storing 6,000 isolated multimodal memories (5MB/payload) indefinitely on local edge node storage.
2. **Intervention**: Running the model to classify and purge data, factoring in the micro-cent compute penalty of running the inference matrix.
3. **Result**: The storage savings from predicted `BIN` actions easily offset the compute overhead, resulting in a **13.5% safe local edge storage reclaimed per cycle (with 3.8% KEEP->BIN error rate)**.
4. **Statistical Proof**: A Chi-Square Test of Independence yielded a p-value of `6.75e-179`, mathematically proving the classifications were based on learned system patterns, not random variance.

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