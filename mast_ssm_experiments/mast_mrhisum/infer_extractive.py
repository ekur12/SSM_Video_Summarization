import os
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MRHiSumDataset
from model_extractive import VideoSummarizationMAST
from collate import mrhisum_collate
import sys

"""
Extractive Inference Script for MR.HiSum using MAST

This script runs frame-level extractive inference on the MR.HiSum dataset using a
trained VideoSummarizationMAST model (trained in train_extractive.py). 
For each video, it computes frame importance scores and saves the valid (non-padded) 
scores to disk for downstream use in pseudo-label construction or evaluation.

The script:
  1. Loads the MR.HiSum dataset from an HDF5 file and split JSON
  2. Loads a trained extractive MAST model checkpoint
  3. Iterates over videos one at a time (batch_size = 1)
  4. Predicts frame importance scores for each video
  5. Applies the temporal mask to remove padded frames
  6. Saves per-video importance scores as `.pt` files

Outputs are written to:
  experiments/{MODEL_TYPE}/extractive_preds/{video_id}.pt

Usage:
    python infer_extractive.py <MODEL_TYPE> <SPLIT>

Arguments:
    MODEL_TYPE (str): Model variant to use (e.g., "transformer", "ssm").
                      Determines the experiment directory and checkpoint path.
    SPLIT (str): Dataset split to run inference on ("train", "val", or "test").

Expected Inputs:
    - HDF5 file containing video frame features:
        /fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum.h5
    - JSON file defining dataset splits:
        /fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum_split.json
    - Trained extractive model checkpoint:
        experiments/{MODEL_TYPE}/extractive/checkpoints/epoch0.pt

"""


# =====================
# Config
# =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_TYPE = sys.argv[1]
SPLIT = sys.argv[2]
# MODEL_TYPE = "transformer"  # or "ssm"
EXP_DIR = f"experiments/{MODEL_TYPE}"
CHECKPOINT = f"{EXP_DIR}/extractive/checkpoints/best.pt"
OUTPUT_DIR = f"{EXP_DIR}/extractive_preds"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================
# Dataset
# =====================
dataset = MRHiSumDataset(
    h5_path="/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum.h5",
    split_json="/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum_split.json",
    split = SPLIT
)

loader = DataLoader(
    dataset,
    batch_size=1,        # safest for variable-length videos
    shuffle=False,
    collate_fn=mrhisum_collate,
    num_workers=4,
    pin_memory=True
)

# =====================
# Load model
# =====================
model = VideoSummarizationMAST(model_type=MODEL_TYPE).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.eval()

print("Loaded model from", CHECKPOINT)

# =====================
# Inference
# =====================
with torch.no_grad():
    for idx, batch in enumerate(tqdm(loader, desc="Extractive inference")):
        frames = batch["frames"].to(DEVICE)   # (1, T, 1024)
        mask = batch["mask"].to(DEVICE)       # (1, T)

        scores = model(frames).squeeze(0)     # (T,)
        mask = mask.squeeze(0)                # (T,)

        valid_scores = scores[mask].cpu()

        video_id = dataset.keys[idx]
        out_path = os.path.join(OUTPUT_DIR, f"{video_id}.pt")

        torch.save(valid_scores, out_path)
