import json, h5py, torch
from torch.utils.data import Dataset

"""
Pseudo-Abstractive Video Summarization Dataset

This module defines a PyTorch Dataset for pseudo-abstractive video
summarization. It pairs pre-extracted video frame features with
pseudo source–target text pairs generated from an extractive
summarization stage.

Each dataset item corresponds to a single video and includes:
    - Video frame features loaded from an HDF5 file.
    - A pseudo source text sequence (e.g., transcript window).
    - A pseudo target summary text.

The dataset is intended for training abstractive video summarization
models that condition on both visual features and text, such as
prefix-based or multimodal sequence-to-sequence models.

Input Files:
    - HDF5 file containing per-video frame features under each video ID.
    - JSONL file where each line is a dictionary with:
        {
            "video_id": <str>,
            "source": <str>,
            "target": <str>
        }

Returned Item Format:
    {
        "video_id": str,
        "video_feats": torch.FloatTensor of shape (T, D),
        "source": str,
        "target": str
    }

Notes:
    - Videos are variable-length; padding and batching must be handled
      by a custom collate function.
    - The HDF5 file is kept open for efficient random access.
    - This dataset is typically used after extractive inference to
      construct training data for an abstractive model.

Dependencies:
    - torch
    - h5py
    - json
"""

class PseudoAbstractiveDataset(Dataset):
    def __init__(self, h5_path, pairs_jsonl):
        self.h5 = h5py.File(h5_path, "r")
        self.items = []
        with open(pairs_jsonl, "r") as f:
            for line in f:
                self.items.append(json.loads(line))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ex = self.items[idx]
        vid = ex["video_id"]
        feats = torch.tensor(self.h5[vid]["features"][:], dtype=torch.float32)  # (T,1024)
        return {
            "video_id": vid,
            "video_feats": feats,
            "source": ex["source"],
            "target": ex["target"],
        }
