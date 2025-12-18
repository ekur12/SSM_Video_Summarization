import h5py
import json
import torch
from torch.utils.data import Dataset

"""
MR.HiSum PyTorch Dataset Wrapper

This module defines a PyTorch Dataset for the MR.HiSum video summarization
dataset. It loads pre-extracted video frame features and corresponding
ground-truth frame-level importance labels from an HDF5 file, using a JSON
split file to determine train/validation/test partitions.

Each dataset item corresponds to a single video and returns:
    - frames: a tensor of shape (T, D), where T is the number of frames and
      D is the feature dimensionality (e.g., 1024).
    - labels: a tensor of shape (T,), containing frame-level importance or
      summary labels.

This dataset is intended for extractive video summarization models, including
temporal encoders such as Transformers, RNNs, or State Space Models (SSMs),
and is compatible with the MR.HiSum reimplementation used in MAST-style
pipelines.

Dependencies:
    - h5py
    - torch
    - json

Example:
    >>> dataset = MRHiSumDataset(
    ...     h5_path="mr_hisum.h5",
    ...     split_json="mr_hisum_split.json",
    ...     split="train"
    ... )
    >>> sample = dataset[0]
    >>> sample["frames"].shape  # (T, 1024)
    >>> sample["labels"].shape  # (T,)
"""


class MRHiSumDataset(Dataset):
    def __init__(self, h5_path, split_json, split="train"):
        self.h5 = h5py.File(h5_path, "r")

        with open(split_json, "r") as f:
            splits = json.load(f)

        self.keys = splits[f"{split}_keys"]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        vid = self.keys[idx]
        grp = self.h5[vid]

        frames = torch.tensor(grp["features"][:], dtype=torch.float32)
        labels = torch.tensor(grp["gt_summary"][:], dtype=torch.float32)

        return {
            "frames": frames,          # (T, 1024)
            "labels": labels           # (T,)
        }
