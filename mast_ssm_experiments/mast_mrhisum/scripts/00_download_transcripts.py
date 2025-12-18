import os, csv, subprocess, pathlib, time
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

"""
Parallel YouTube Transcript Downloader (MR.HiSum)

This script downloads English auto-generated subtitles for MR.HiSum videos
using yt-dlp. Subtitles are saved in WebVTT (.vtt) format and organized
per-video in a structured directory layout.

The script is designed to be:
    - Idempotent: Videos with existing .vtt files are skipped.
    - Parallelized: Uses multiprocessing to speed up downloads.
    - Quiet: Suppresses yt-dlp output for clean progress tracking.

Input:
    - A metadata CSV file containing video identifiers and YouTube IDs.
      Required columns:
          - video_id
          - youtube_id

Output:
    data/transcripts/
        └── <video_id>/
            └── <youtube_id>.vtt

Key Features:
    - Automatically skips videos whose subtitles have already been downloaded.
    - Downloads only auto-generated English subtitles (no video files).
    - Uses tqdm for progress monitoring across parallel workers.
    - Safe to re-run multiple times without overwriting existing data.

Usage:
    python download_transcripts.py

Dependencies:
    - yt-dlp (must be available in PATH)
    - tqdm
    - multiprocessing
    - csv

Notes:
    - Some videos may no longer be available on YouTube; these will be silently
      skipped by yt-dlp.
    - The script assumes sufficient disk space for transcript storage.
    - Recommended for execution on a multi-core machine or HPC login node.

Intended Use:
    This script is part of the MR.HiSum preprocessing pipeline and is used to
    obtain transcripts for downstream extractive and abstractive video
    summarization tasks.
"""

META = "/fs/clip-scratch/ekurella/mast_ssm_experiments/MR.HiSum/dataset/metadata.csv"
OUT  = "data/transcripts"

pathlib.Path(OUT).mkdir(parents=True, exist_ok=True)

def already_done(outdir):
    return any(f.endswith(".vtt") for f in os.listdir(outdir)) if os.path.exists(outdir) else False

def download_one(row):
    vid = row["video_id"]
    yid = row["youtube_id"]

    outdir = os.path.join(OUT, vid)
    os.makedirs(outdir, exist_ok=True)

    # ✅ skip if already downloaded
    if already_done(outdir):
        return "skipped"

    cmd = [
        "yt-dlp",
        f"https://www.youtube.com/watch?v={yid}",
        "--skip-download",
        "--write-auto-sub",
        "--sub-lang", "en",
        "--sub-format", "vtt",
        "-o", os.path.join(outdir, "%(id)s.%(ext)s"),
        "--quiet",
        "--no-warnings"
    ]

    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return "downloaded"

if __name__ == "__main__":
    with open(META, "r") as f:
        rows = list(csv.DictReader(f))

    workers = min(16, cpu_count())

    start = time.time()
    downloaded = skipped = 0

    with Pool(workers) as p:
        for result in tqdm(
            p.imap_unordered(download_one, rows),
            total=len(rows),
            desc="Downloading subtitles",
            unit="video"
        ):
            if result == "downloaded":
                downloaded += 1
            else:
                skipped += 1

    elapsed = time.time() - start
    print(f"\nDone in {elapsed/60:.1f} min")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped (already existed): {skipped}")
