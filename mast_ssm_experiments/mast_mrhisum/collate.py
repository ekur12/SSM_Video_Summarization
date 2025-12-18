import torch
from torch.nn.utils.rnn import pad_sequence
"""Collation utilities for MRHiSum datasets.

This module provides a collate function used to turn a list of variable-length
per-frame feature sequences into a padded batch suitable for PyTorch models.

Functions
---------
mrhisum_collate(batch)
    Pad a batch of examples (each a dict with "frames" and "labels") into tensors:
    - "frames": (B, T_max, D) float tensor padded with 0.0
    - "labels": (B, T_max) tensor padded with 0.0
    - "mask": (B, T_max) boolean tensor, True for valid frames
    - "lengths": (B,) long tensor with original sequence lengths

Notes
-----
- Uses torch.nn.utils.rnn.pad_sequence with batch_first=True.
- Padding value is 0.0 for both frames and labels.
- The mask is a boolean tensor where True indicates a real frame (not padding).
"""

def mrhisum_collate(batch):
    """
    batch: list of dicts with keys:
        frames: (T, D)
        labels: (T,)
    """

    frames = [item["frames"] for item in batch]
    labels = [item["labels"] for item in batch]

    lengths = torch.tensor([f.size(0) for f in frames])

    # Pad to max T in batch
    frames_padded = pad_sequence(
        frames, batch_first=True, padding_value=0.0
    )  # (B, T_max, D)

    labels_padded = pad_sequence(
        labels, batch_first=True, padding_value=0.0
    )  # (B, T_max)

    # Mask: 1 = real frame, 0 = padding
    mask = torch.arange(frames_padded.size(1))[None, :] < lengths[:, None]
    mask = mask.to(torch.bool)

    return {
        "frames": frames_padded,
        "labels": labels_padded,
        "mask": mask,
        "lengths": lengths,
    }
