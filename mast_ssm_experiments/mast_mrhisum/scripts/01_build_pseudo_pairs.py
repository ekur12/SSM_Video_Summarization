import os, json, glob
import torch
import webvtt
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import sys

"""
Pseudo Text-Pair Construction for Abstractive Video Summarization

This script constructs pseudo source–target text pairs for training an
abstractive video summarization model. It bridges the extractive and
abstractive stages of a MAST-style pipeline by using extractive frame-
importance predictions to select salient transcript regions, which are
then summarized into pseudo-target texts.

Pipeline Overview:
    1. Load frame-level importance scores produced by an extractive model.
    2. Identify the most salient temporal window using top-k frame scores.
    3. Align the selected frame window with transcript timestamps.
    4. Extract the corresponding transcript text as a pseudo source.
    5. Generate a pseudo target summary using a pretrained text summarizer.
    6. Write the resulting (source, target) pairs to JSONL files.

Input:
    - Extractive frame-importance predictions (.pt files), one per video.
    - WebVTT (.vtt) transcript files with timestamped segments.
    - Dataset split definition JSON (train/val).

Output:
    experiments/<model_type>/pseudo_pairs/
        ├── train.jsonl
        └── val.jsonl

Each JSONL line has the format:
    {
        "video_id": <str>,
        "source": <str>,   # transcript window text
        "target": <str>    # generated summary
    }

Key Features:
    - Idempotent execution via append mode and existing-ID checking.
    - Robust handling of missing transcripts and short text segments.
    - Temporal alignment between frame indices and transcript timestamps.
    - Modular design to support different extractive model variants.

Usage:
    python build_pseudo_pairs.py <model_type>

Arguments:
    model_type (str): Extractive model type used to generate frame scores.
        Determines experiment directory structure.

Hyperparameters:
    TOP_PCT (float): Fraction of top-scoring frames used to define the
        salient temporal window.
    MIN_CHARS (int): Minimum transcript length required to keep a sample.
    MAX_SUM_TOKENS (int): Maximum number of tokens for generated summaries.

Dependencies:
    - torch
    - transformers
    - webvtt-py
    - tqdm

Notes:
    - The summarizer is run in inference mode on GPU for efficiency.
    - Frame indices are assumed to correspond monotonically to transcript
      time (in seconds).
    - The script is safe to re-run multiple times without duplicating data.

Intended Use:
    This script is used to generate pseudo-supervision for training
    abstractive video summarization models when human-written summaries
    are unavailable or limited.
"""

# ======================
# PATHS / CONFIG
# ======================
SPLIT_JSON = "/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/mr_hisum_split.json"
TRANS_DIR  = "data/transcripts"
MODEL_TYPE = sys.argv[1]
EXP_DIR = f"experiments/{MODEL_TYPE}"
PRED_DIR   = f"{EXP_DIR}/extractive_preds"
OUT_DIR    = f"{EXP_DIR}/pseudo_pairs"

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

TOP_PCT = 0.15
MIN_CHARS = 50
MAX_SUM_TOKENS = 64

os.makedirs(OUT_DIR, exist_ok=True)

# ======================
# LOAD SUMMARIZER
# ======================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
summarizer = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).eval().cuda()

# ======================
# UTILS
# ======================
def parse_time(t):
    hh, mm, ss = t.split(":")
    return int(hh)*3600 + int(mm)*60 + float(ss)

def load_vtt(video_id):
    folder = os.path.join(TRANS_DIR, video_id)
    files = glob.glob(os.path.join(folder, "*.vtt"))
    return files[0] if files else None

def read_vtt_segments(vtt_file):
    segments = []
    for c in webvtt.read(vtt_file):
        segments.append((
            parse_time(c.start),
            parse_time(c.end),
            c.text.replace("\n", " ")
        ))
    return segments

def extract_window(segments, t0, t1):
    texts = []
    for s, e, txt in segments:
        if e >= t0 and s <= t1:
            texts.append(txt)
    return " ".join(texts).strip()

def summarize(text):
    inp = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to("cuda")

    with torch.no_grad():
        out = summarizer.generate(
            **inp,
            max_new_tokens=MAX_SUM_TOKENS,
            num_beams=4
        )

    return tokenizer.decode(out[0], skip_special_tokens=True)

def load_existing_ids(jsonl_path):
    """Load already-processed video_ids to avoid recomputation."""
    if not os.path.exists(jsonl_path):
        return set()
    ids = set()
    with open(jsonl_path) as f:
        for line in f:
            try:
                ex = json.loads(line)
                ids.add(ex["video_id"])
            except json.JSONDecodeError:
                continue
    return ids

# ======================
# MAIN
# ======================
splits = json.load(open(SPLIT_JSON))

for split_name in ["train", "val"]:
    out_file = os.path.join(OUT_DIR, f"{split_name}.jsonl")
    keys = splits[f"{split_name}_keys"]

    existing_ids = load_existing_ids(out_file)

    kept = 0
    skipped_existing = 0
    skipped_no_trans = 0
    skipped_short = 0

    print(
        f"\n▶ Processing split: {split_name} "
        f"({len(keys)} videos, {len(existing_ids)} already done)"
    )

    # APPEND mode (important!)
    with open(out_file, "a") as wf:
        for vid in tqdm(keys, desc=f"{split_name}", ncols=100):

            # ✅ Skip if already processed
            if vid in existing_ids:
                skipped_existing += 1
                continue

            pred_path = os.path.join(PRED_DIR, f"{vid}.pt")
            if not os.path.exists(pred_path):
                continue

            scores = torch.load(pred_path)
            T = scores.numel()

            vtt_file = load_vtt(vid)
            if vtt_file is None:
                skipped_no_trans += 1
                continue

            segments = read_vtt_segments(vtt_file)

            k = max(1, int(TOP_PCT * T))
            top_idx = torch.topk(scores, k=k).indices.sort().values

            t0 = float(top_idx[0].item())
            t1 = float(top_idx[-1].item())

            pseudo_source = extract_window(segments, t0, t1)
            if len(pseudo_source) < MIN_CHARS:
                skipped_short += 1
                continue

            pseudo_target = summarize(pseudo_source)

            wf.write(json.dumps({
                "video_id": vid,
                "source": pseudo_source,
                "target": pseudo_target
            }) + "\n")

            kept += 1

    print(
        f"[{split_name}] wrote {kept} | "
        f"skipped existing: {skipped_existing} | "
        f"skipped no transcript: {skipped_no_trans} | "
        f"skipped short: {skipped_short}"
    )
