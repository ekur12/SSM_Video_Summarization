# MR.HiSum Video Summarization

This repository contains a refactored implementation of **MAST**, a multi-stage
video summarization framework, adapted for the **MR.HiSum** dataset. The pipeline
combines **extractive** and **abstractive** summarization, leveraging both
Transformer-based models and **Mamba State Space Models (SSMs)** for temporal
modeling, and a **prefix-conditioned BART** model for abstractive generation.

The framework is designed for controlled architectural comparisons and
end-to-end evaluation of multimodal video summarization systems.

---

## Overview

The summarization pipeline consists of four stages:

1. **Extractive Summarization**  
   Frame-level importance prediction using either:
   - Transformer encoders
   - Mamba SSM encoders

2. **Pseudo Pair Construction**  
   Salient transcript segments are aligned with extractive predictions to
   create pseudo source–target text pairs.

3. **Abstractive Summarization**  
   A prefix-based BART model generates natural language summaries conditioned
   on both video features and text.

4. **Evaluation**  
   Generated summaries are evaluated using ROUGE metrics and qualitative
   inspection.

---

## Repository Structure

```text
.
├── constraints.txt
├── mast_mrhisum/
│   ├── abstractive/
│   │   ├── dataset_abstractive.py
│   │   ├── model_prefix_bart.py
│   │   ├── train_abstractive.py
│   │   └── infer_and_eval_abstractive.py
│   ├── collate.py
│   ├── dataset.py
│   ├── model_extractive.py
│   ├── train_extractive.py
│   ├── infer_extractive.py
│   ├── scripts/
│   │   ├── 00_download_transcripts.py
│   │   └── 01_build_pseudo_pairs.py
│   ├── experiments/
│   │   ├── transformer/
│   │   └── ssm/
│   ├── run_extractive_experiment.sh
│   ├── run_abstractive_experiment.sh
│   ├── compare_models.py
│   ├── num_parameters.ipynb
│   └── README.md
