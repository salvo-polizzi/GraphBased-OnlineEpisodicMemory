# Graph-Based Online Episodic Memory Retrieval

Bachelor's thesis project (University of Catania, A.A. 2024–2025), supervised by [Prof. Antonino Furnari](https://scholar.google.com/citations?user=eXREn_EAAAAJ).

Full thesis PDF: [thesis.pdf](thesis.pdf)

## Overview

This project investigates **Online Episodic Memory Retrieval (OEMR)** for Natural Language Queries (NLQs) on egocentric video using **Egocentric Action Scene Graphs (EASGs)** as a structured, incrementally built local memory. Instead of scanning raw video frames at query time, the system encodes actions, involved objects, and relationships into textualized scene graphs with `PRE`, `PNR`, and `POST` frame groundings.

## Main Contributions

- **Benchmark Construction:** Aligned Ego4D NLQ annotations with EASG annotations across 27 overlapping videos (793 initial NLQs → 130 temporally aligned queries → 84 action-focused *"what I did"* queries filtered via zero-shot NLI using `facebook/bart-large-mnli`).
- **Graph-to-Text Serialization & Baselines:** Implemented Triplet and Incident graph encodings and compared LLM-based retrieval (`deepseek-reasoner`, 7.86% mIoU with Incident encoding) against a re-trained VSLNet baseline (6.57% mIoU on a leak-free filtered Ego4D split).
- **RAG & Contrastive Metric Learning:** Evaluated Retrieval-Augmented Generation (RAG) with `all-MiniLM-L6-v2` embeddings and temporal window expansion (up to 6.73% mIoU), generated 329 synthetic queries across 57 videos with Gemini 2.5 Flash, and trained a Siamese MLP contrastive model in PyTorch (`TextContrastiveModel`).
- **Oracle Analysis:** Achieved 12.03% mIoU on the 46 benchmark queries with temporally overlapping ground-truth EASGs, identifying EASG annotation sparsity as the primary bottleneck.

## Repository Structure

- `thesis.pdf` — Full bachelor's thesis report.
- `scripts/`
  - `create_benchmark.py` — Benchmark alignment and filtering pipeline.
  - `graph_encoders.py` — Triplet and Incident graph-to-text encoders.
  - `graph_memory.py` — Graph memory utilities.
  - `prompting.py` — LLM prompting and response parsing.
  - `data_augment.py` — Synthetic query generation with Gemini 2.5 Flash.
  - `eval.py` — Temporal localization evaluation (`Recall@k, IoU=m` and `mIoU`).
- `data/` — Benchmark and intermediate files (`benchmark.json`, `graphs.csv`, `queries_classification.json`, `simple_llm_preds_triplet.json`).
- `Ego4D_NLQ_Benchmark_baseline.ipynb`, `docs.ipynb` — Experimentation and documentation notebooks.
