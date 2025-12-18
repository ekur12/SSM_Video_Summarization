import torch
from torch.utils.data import DataLoader
from torch.nn.functional import binary_cross_entropy_with_logits

from dataset import MRHiSumDataset
from model_extractive import VideoSummarizationMAST
from collate import mrhisum_collate
import os
import sys

"""
Extractive Video Summarization Training Script (MR.HiSum / MAST)

This script trains a MAST-style extractive video summarization model on the
MR.HiSum dataset. It supports multiple temporal encoder variants (Transformer
or State Space Model) and optimizes frame-level importance predictions using
binary cross-entropy loss.

The training pipeline consists of:
    1. Loading pre-extracted video features and frame-level labels from HDF5.
    2. Batching variable-length videos using a custom collate function.
    3. Training a VideoSummarizationMAST model to predict frame-importance
       logits for each frame.
    4. Evaluating on a validation split after each epoch.
    5. Saving checkpoints and tracking the best-performing model.

Usage:
    python train_extractive.py <model_type>

Arguments:
    model_type (str): Temporal encoder type to use. Must be one of:
        {"transformer", "ssm"}.

Example:
    python train_extractive.py transformer
    python train_extractive.py ssm

Inputs:
    - HDF5 file containing video frame features and ground-truth summaries.
    - JSON file specifying train/validation splits.
    - Custom collate function for padding and masking variable-length videos.

Outputs:
    - Checkpoints saved to:
        experiments/<model_type>/extractive/checkpoints/
    - Best model weights saved as:
        best.pt
    - Training and validation loss logs printed to stdout.

Loss Function:
    Binary cross-entropy with logits is applied only to valid (non-padded)
    frames using a boolean mask.

Notes:
    - This script assumes preprocessed MR.HiSum features with dimensionality
      1024 per frame.
    - Variable-length sequences are handled via masking in the loss.
    - Validation loss is used to select the best model checkpoint.
    - Designed for research experimentation and architectural ablations.

Dependencies:
    - torch
    - h5py
    - MRHiSumDataset
    - VideoSummarizationMAST
    - mrhisum_collate
"""

MODEL_TYPE = sys.argv[1]
# MODEL_TYPE = "transformer" # or "ssm"
EXP_DIR = f"experiments/{MODEL_TYPE}"

# os.makedirs("checkpoints", exist_ok=True)
CKPT_DIR = os.path.join(EXP_DIR, "extractive","checkpoints")
LOG_DIR = os.path.join(EXP_DIR, "extractive", "logs")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

dataset = MRHiSumDataset(
    h5_path="/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum.h5",
    split_json="/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum_split.json",
    split="train"
)

loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=mrhisum_collate,)

val_dataset = MRHiSumDataset(
    h5_path="/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum.h5",
    split_json="/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum_split.json",
    split="val"
)

val_loader = DataLoader(
    val_dataset,
    batch_size=2,
    shuffle=False,
    collate_fn=mrhisum_collate
)


model = VideoSummarizationMAST(model_type=MODEL_TYPE).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 5

best_val_loss = float("inf")

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    for step, batch in enumerate(loader):
        frames = batch["frames"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)

        preds = model(frames)
        loss = binary_cross_entropy_with_logits(
            preds[mask],
            labels[mask]
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

        if step % 10 == 0:
            print(f"Epoch {epoch} Step {step} Loss {loss.item():.4f}")

    # torch.save(
    #     model.state_dict(),
    #     f"{CKPT_DIR}/epoch{epoch}.pt"
    # )

    # =====================
    # VALIDATION
    # =====================
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch in val_loader:
            frames = batch["frames"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)

            preds = model(frames)

            loss = binary_cross_entropy_with_logits(
                preds[mask],
                labels[mask]
            )

            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(f"Epoch {epoch} | Val Loss: {val_loss:.4f}")

    # =====================
    # SAVE CHECKPOINT
    # =====================
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "val_loss": val_loss,
            "model_type": MODEL_TYPE,
        },
        f"{CKPT_DIR}/epoch{epoch}.pt"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(
            model.state_dict(),
            f"{CKPT_DIR}/best.pt"
        )
        print("💾 Saved best model")

    print(f"Epoch {epoch} Avg Loss {epoch_loss / len(loader):.4f}")
