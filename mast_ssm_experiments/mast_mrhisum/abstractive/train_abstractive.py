import os
import json
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm

from dataset_abstractive import PseudoAbstractiveDataset
from model_prefix_bart import PrefixVideoBART
import matplotlib.pyplot as plt
import sys

"""
Abstractive Video Summarization Training Script

This script trains an abstractive video summarization model using
pseudo-supervised source–target text pairs. The model conditions on both
video frame features and text inputs using a prefix-based multimodal
BART architecture.

Pipeline Overview:
    1. Load pseudo-abstractive training and validation datasets consisting of:
        - Video frame features (from HDF5)
        - Pseudo source text (e.g., salient transcript windows)
        - Pseudo target summaries
    2. Pad variable-length video features and tokenize text using a custom
       collate function.
    3. Train a PrefixVideoBART model with teacher forcing.
    4. Evaluate on a validation split after each epoch.
    5. Save checkpoints, loss logs, and training visualizations.

Usage:
    python train_abstractive.py <model_type>

Arguments:
    model_type (str): Temporal encoder variant used in the extractive stage
        (e.g., "transformer" or "ssm"). Determines experiment directory paths.

Inputs:
    - HDF5 file containing per-video frame features.
    - JSONL files with pseudo source–target pairs for training and validation.

Outputs:
    experiments/<model_type>/abstractive/
        ├── checkpoints/
        │   ├── epoch*.pt
        │   └── best.pt
        └── logs/
            ├── abstractive_loss.json
            ├── abstractive_epoch_loss.json
            ├── abstractive_val_loss.json
            ├── abstractive_loss.png
            └── abstractive_epoch_loss.png

Model:
    PrefixVideoBART
        - Video features are projected into a fixed-length prefix.
        - Text is generated using a pretrained BART decoder.
        - Training is performed with cross-entropy loss, ignoring padding tokens.

Training Details:
    - Optimizer: AdamW
    - Loss: Sequence-to-sequence cross-entropy
    - Variable-length video sequences are padded per batch.
    - Best model selection is based on validation loss.

Notes:
    - The script supports GPU acceleration and pinned memory for efficiency.
    - persistent_workers is enabled for stable multi-worker data loading.
    - Safe to resume training from saved checkpoints if desired.

Dependencies:
    - torch
    - transformers
    - matplotlib
    - tqdm

Intended Use:
    This script represents the abstractive training stage of a multi-step
    video summarization pipeline and is used after extractive inference and
    pseudo-pair construction.
"""


# =====================
# CONFIG
# =====================
H5 = "/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum.h5"
# MODEL_TYPE = "transformer"  # or "ssm"
MODEL_TYPE = sys.argv[1]
EXP_DIR = f"experiments/{MODEL_TYPE}"
TRAIN_JSON = f"{EXP_DIR}/pseudo_pairs/train.jsonl"
VAL_JSON   = f"{EXP_DIR}/pseudo_pairs/val.jsonl"   # optional
BART_MODEL = "sshleifer/distilbart-cnn-12-6"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 8
NUM_WORKERS = 4
LR = 5e-5
EPOCHS = 4

CHECKPOINT_DIR = f"{EXP_DIR}/abstractive/checkpoints"
LOG_DIR = f"{EXP_DIR}/abstractive/logs"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# =====================
# TOKENIZER
# =====================
tokenizer = AutoTokenizer.from_pretrained(BART_MODEL)

# =====================
# COLLATE FUNCTION
# =====================
def collate(batch):
    """
    Pads variable-length video features and tokenizes text.
    """
    # ---- Video features ----
    maxT = max(x["video_feats"].shape[0] for x in batch)
    feat_dim = batch[0]["video_feats"].shape[1]

    video_feats = torch.zeros(len(batch), maxT, feat_dim)
    for i, x in enumerate(batch):
        t = x["video_feats"].shape[0]
        video_feats[i, :t] = x["video_feats"]

    # ---- Text ----
    src_texts = [x["source"] for x in batch]
    tgt_texts = [x["target"] for x in batch]

    enc = tokenizer(
        src_texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    dec = tokenizer(
        tgt_texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    labels = dec["input_ids"]
    labels[labels == tokenizer.pad_token_id] = -100

    return {
        "video_feats": video_feats,
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
    }

# =====================
# DATASET & DATALOADER
# =====================
train_dataset = PseudoAbstractiveDataset(H5, TRAIN_JSON)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=True
)

val_dataset = PseudoAbstractiveDataset(H5, VAL_JSON)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

# =====================
# MODEL
# =====================
model = PrefixVideoBART(
    bart_name=BART_MODEL,
    feat_dim=1024,
    prefix_len=16
).to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# =====================
# TRAINING
# =====================
loss_log = []
global_step = 0

print(f"▶ Starting abstractive training on {len(train_dataset)} samples")

epoch_loss_log = []
best_val_loss = float('inf')
val_loss_log = []

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0

    pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch}",
        dynamic_ncols=True
    )

    for batch in pbar:
        batch = {
            k: v.to(DEVICE, non_blocking=True)
            for k, v in batch.items()
        }

        out = model(**batch)
        loss = out.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        loss_log.append(loss_val)
        epoch_loss += loss_val

        pbar.set_postfix(loss=f"{loss_val:.4f}")

        # ---- Optional step logging ----
        if global_step % 50 == 0:
            print(f"Step {global_step} | loss {loss_val:.4f}")

        global_step += 1

    avg_epoch_loss = epoch_loss / len(train_loader)
    epoch_loss_log.append(avg_epoch_loss)
    print(f"✔ Epoch {epoch} avg loss: {avg_epoch_loss:.4f}")

    # =====================
    # VALIDATION
    # =====================
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch in val_loader:
            batch = {
                k: v.to(DEVICE, non_blocking=True)
                for k, v in batch.items()
            }
            out = model(**batch)
            val_loss += out.loss.item()

    val_loss /= len(val_loader)
    val_loss_log.append(val_loss)

    print(f"✔ Epoch {epoch} val loss: {val_loss:.4f}")

    # ---- Save checkpoint (per epoch) ----
    ckpt_path = os.path.join(
        CHECKPOINT_DIR,
        f"epoch{epoch}.pt"
    )
    torch.save(model.state_dict(), ckpt_path)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch

        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_loss": val_loss,
                "model_type": MODEL_TYPE,
            },
            os.path.join(CHECKPOINT_DIR, "best.pt")
        )

        print(f"🌟 New best model at epoch {epoch} (val loss = {val_loss:.4f})")

    print(f"💾 Saved checkpoint to {ckpt_path}")

# =====================
# SAVE LOSS LOG
# =====================
loss_path = os.path.join(LOG_DIR, "abstractive_loss.json")
with open(loss_path, "w") as f:
    json.dump(loss_log, f)

print(f"📈 Saved loss log to {loss_path}")

epoch_loss_path = os.path.join(LOG_DIR, "abstractive_epoch_loss.json")
with open(epoch_loss_path, "w") as f:
    json.dump(epoch_loss_log, f)

print(f"📈 Saved epoch loss log to {epoch_loss_path}")

val_loss_path = os.path.join(LOG_DIR, "abstractive_val_loss.json")
with open(val_loss_path, "w") as f:
    json.dump(val_loss_log, f)

print(f"📈 Saved val loss log to {val_loss_path}")

print("✅ Abstractive training complete")

# =====================
# VISUALIZE LOSS
# =====================

plt.figure(figsize=(8, 5))
plt.plot(loss_log)
plt.xlabel("Training step")
plt.ylabel("Loss")
plt.title("Abstractive Training Loss")
plt.grid(True)

plot_path = os.path.join(LOG_DIR, "abstractive_loss.png")
plt.savefig(plot_path)
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(
    range(len(epoch_loss_log)),
    epoch_loss_log,
    marker="o",
    linewidth=2
)
plt.xlabel("Epoch")
plt.ylabel("Average Loss")
plt.title("Abstractive Training Loss (Avg per Epoch)")
plt.grid(True)

epoch_plot_path = os.path.join(LOG_DIR, "abstractive_epoch_loss.png")
plt.savefig(epoch_plot_path)
plt.close()

print(f"📊 Saved loss plots to {plot_path}")

