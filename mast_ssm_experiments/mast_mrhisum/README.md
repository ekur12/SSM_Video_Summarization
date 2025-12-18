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
├── constraints.txt  # Constraints for package versions for Mamba installation
└── mast_mrhisum # Main directory for MR.HiSum experiments
    ├── abstractive # Abstractive summarization module
    │   ├── dataset_abstractive.py # Dataset handling for abstractive summarization
    │   ├── infer_and_eval_abstractive.py # Inference and evaluation script for abstractive summarization
    │   ├── model_prefix_bart.py # BART model implementation for prefix-based summarization
    │   └── train_abstractive.py # Training script for abstractive summarization
    ├── abstractive_train_val_loss_comparison.png # Loss comparison figure for abstractive training and validation
    ├── collate.py # Collate function for data loading
    ├── compare_models.py # Script to compare different models' performance
    ├── dataset.py # Dataset handling for extractive summarization
    ├── experiments # Directory containing experiment results
    │   ├── figures # Figures comparing model performances
    │   │   ├── avg_metric_comparison.png
    │   │   ├── bertscore_comparison.png
    │   │   ├── rouge1_comparison.png
    │   │   ├── rouge2_comparison.png
    │   │   └── rougeL_comparison.png
    │   ├── ssm # Mamba SSM experiment results
    │   │   ├── abstractive
    │   │   │   └── logs
    │   │   │       ├── abstractive_epoch_loss.json
    │   │   │       ├── abstractive_epoch_loss.png
    │   │   │       ├── abstractive_loss.json
    │   │   │       ├── abstractive_loss.png
    │   │   │       └── abstractive_val_loss.json
    │   │   ├── extractive
    │   │   │   └── logs
    │   │   ├── outputs
    │   │   │   ├── figures
    │   │   │   │   ├── rouge1_hist.png
    │   │   │   │   ├── rouge2_hist.png
    │   │   │   │   └── rougeL_hist.png
    │   │   │   ├── generated_with_scores.jsonl
    │   │   │   └── qualitative_examples.json
    │   │   └── pseudo_pairs
    │   │       ├── train.jsonl
    │   │       └── val.jsonl
    │   └── transformer # Transformer experiment results
    │       ├── abstractive
    │       │   └── logs
    │       │       ├── abstractive_epoch_loss.json
    │       │       ├── abstractive_epoch_loss.png
    │       │       ├── abstractive_loss.json
    │       │       ├── abstractive_loss.png
    │       │       └── abstractive_val_loss.json
    │       ├── extractive
    │       │   └── logs
    │       ├── outputs
    │       │   ├── figures
    │       │   │   ├── rouge1_hist.png
    │       │   │   ├── rouge2_hist.png
    │       │   │   └── rougeL_hist.png
    │       │   ├── generated_with_scores.jsonl
    │       │   └── qualitative_examples.json
    │       └── pseudo_pairs
    │           ├── train.jsonl
    │           └── val.jsonl
    ├── infer_extractive.py # Inference and evaluation script for extractive summarization
    ├── model_extractive.py # Transformer-based model for extractive summarization
    ├── num_parameters.ipynb
    ├── README.md # This README file
    ├── run_abstractive_experiment.sh # Script to run abstractive summarization experiments
    ├── run_extractive_experiment.sh # Script to run extractive summarization experiments
    ├── scripts # Scripts for data processing and pseudo-pair construction
    │   ├── 00_download_transcripts.py # Script to download video transcripts
    │   └── 01_build_pseudo_pairs.py # Script to build pseudo-pairs from transcripts
    └── train_extractive.py # Training script for extractive summarization

