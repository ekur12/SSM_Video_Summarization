import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from rouge_score import rouge_scorer
from tqdm import tqdm

from dataset_abstractive import PseudoAbstractiveDataset
from model_prefix_bart import PrefixVideoBART
import sys

"""
Abstractive Video Summarization Inference and Evaluation

This script performs inference and evaluation for an abstractive video
summarization model trained using pseudo-supervision. It loads a trained
PrefixVideoBART model, generates natural language summaries for each video
in the validation set, and evaluates the generated summaries using ROUGE
metrics.

Pipeline Overview:
    1. Load pseudo-abstractive validation examples consisting of:
        - Video frame features
        - Pseudo source text (e.g., transcript window)
        - Reference target summaries
    2. Encode text inputs using a pretrained BART tokenizer.
    3. Generate abstractive summaries conditioned on both video features
       and text using a prefix-based multimodal BART model.
    4. Compute ROUGE-1, ROUGE-2, and ROUGE-L scores against reference summaries.
    5. Save generated outputs, evaluation scores, qualitative examples,
       and metric visualizations.

Inputs:
    - HDF5 file containing per-video frame features.
    - JSONL file with pseudo source–target pairs (validation split).
    - Trained abstractive model checkpoint.

Outputs:
    experiments/<model_type>/outputs/
        ├── generated_with_scores.jsonl
        ├── qualitative_examples.json
        └── figures/
            ├── rouge1_hist.png
            ├── rouge2_hist.png
            └── rougeL_hist.png

Each generated JSONL record contains:
    {
        "video_id": <str>,
        "source": <str>,
        "reference": <str>,
        "generated": <str>,
        "rouge": {
            "rouge1": <float>,
            "rouge2": <float>,
            "rougeL": <float>
        }
    }

Usage:
    python infer_and_eval_abstractive.py <model_type>

Arguments:
    model_type (str): Extractive/temporal model variant used in the pipeline
        (e.g., "transformer" or "ssm"). Determines experiment directory paths.

Evaluation:
    - ROUGE-1, ROUGE-2, and ROUGE-L F1 scores are computed per example.
    - Histograms of score distributions are saved for diagnostic analysis.
    - Mean ROUGE scores are printed to stdout.

Notes:
    - Inference is performed with batch size 1 to ensure stable generation.
    - The model runs in evaluation mode with gradients disabled.
    - This script is safe to re-run and will overwrite output files.

Dependencies:
    - torch
    - transformers
    - rouge-score
    - matplotlib
    - tqdm

Intended Use:
    This script represents the final evaluation stage of a multi-step
    video summarization pipeline and is used to assess the quality of
    generated abstractive summaries.
"""

# =====================
# CONFIG
# =====================
H5 = "/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum.h5"
MODEL_TYPE = sys.argv[1]
# MODEL_TYPE = "transformer"  # or "ssm"
EXP_DIR = f"experiments/{MODEL_TYPE}"
JSONL = f"{EXP_DIR}/pseudo_pairs/val.jsonl"
CHECKPOINT = f"{EXP_DIR}/abstractive/checkpoints/best.pt"
BART = "sshleifer/distilbart-cnn-12-6"

OUT_DIR = f"{EXP_DIR}/outputs"
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

OUT_JSONL = os.path.join(OUT_DIR, "generated_with_scores.jsonl")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1                 # safest for generation
NUM_WORKERS = 4
MAX_NEW_TOKENS = 128

# =====================
# TOKENIZER
# =====================
tokenizer = AutoTokenizer.from_pretrained(BART)

# =====================
# DATA
# =====================
dataset = PseudoAbstractiveDataset(H5, JSONL)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

# =====================
# MODEL
# =====================
model = PrefixVideoBART(
    bart_name=BART,
    feat_dim=1024,
    prefix_len=16
).to(DEVICE)

ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()

# =====================
# ROUGE
# =====================
scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True
)

rouge_scores = {
    "rouge1": [],
    "rouge2": [],
    "rougeL": []
}

examples_for_inspection = []

# =====================
# INFERENCE + EVAL
# =====================
with open(OUT_JSONL, "w") as wf, torch.no_grad():
    for ex in tqdm(dataset, desc="Infer + Eval", dynamic_ncols=True):

        # ---- Inputs ----
        video_feats = ex["video_feats"].unsqueeze(0).to(DEVICE)

        enc = tokenizer(
            ex["source"],
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(DEVICE)

        # ---- Generate ----
        gen_ids = model.generate(
            video_feats=video_feats,
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=4
        )

        generated = tokenizer.decode(
            gen_ids[0],
            skip_special_tokens=True
        )

        reference = ex["target"]

        # ---- ROUGE ----
        scores = scorer.score(reference, generated)
        for k in rouge_scores:
            rouge_scores[k].append(scores[k].fmeasure)

        # ---- Save example ----
        record = {
            "video_id": ex["video_id"],
            "source": ex["source"],
            "reference": reference,
            "generated": generated,
            "rouge": {
                k: scores[k].fmeasure for k in scores
            }
        }

        wf.write(json.dumps(record) + "\n")

        # Keep a few for qualitative inspection
        if len(examples_for_inspection) < 10:
            examples_for_inspection.append(record)

# =====================
# VISUALIZATIONS
# =====================

# ---- ROUGE histograms ----
for metric, vals in rouge_scores.items():
    plt.figure()
    plt.hist(vals, bins=30)
    plt.title(f"{metric.upper()} distribution")
    plt.xlabel(metric)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{metric}_hist.png"))
    plt.close()

# ---- Print final averages ----
print("\n📊 FINAL ROUGE SCORES")
for k, v in rouge_scores.items():
    print(f"{k}: {np.mean(v):.4f}")

# ---- Save qualitative examples ----
qual_path = os.path.join(OUT_DIR, "qualitative_examples.json")
with open(qual_path, "w") as f:
    json.dump(examples_for_inspection, f, indent=2)

print(f"\n✅ Saved:")
print(f"• Generated summaries: {OUT_JSONL}")
print(f"• Qualitative examples: {qual_path}")
print(f"• ROUGE histograms: {FIG_DIR}")
