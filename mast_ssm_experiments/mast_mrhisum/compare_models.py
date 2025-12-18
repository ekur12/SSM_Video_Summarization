"""
Compare summarization quality between Transformer and SSM models.

Run with:
    conda activate mast_aux   (or whichever env has bert-score + transformers)
    python compare_models.py
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from bert_score import score as bert_score

# -----------------------
# PATHS
# -----------------------
FILES = {
    "Transformer": "experiments/transformer/outputs/generated_with_scores.jsonl",
    "SSM":         "experiments/ssm/outputs/generated_with_scores.jsonl",
}

OUT_DIR = "experiments/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------
# LOAD DATA
# -----------------------
def load_outputs(path):
    refs = []
    gens = []
    rouges = {"rouge1": [], "rouge2": [], "rougeL": []}

    with open(path) as f:
        for line in f:
            ex = json.loads(line)
            refs.append(ex["reference"])
            gens.append(ex["generated"])
            for k in rouges:
                rouges[k].append(ex["rouge"][k])

    return refs, gens, rouges


results = {}
for model, path in FILES.items():
    refs, gens, rouges = load_outputs(path)
    results[model] = {
        "refs": refs,
        "gens": gens,
        "rouge": rouges
    }

# -----------------------
# BERTScore
# -----------------------
print("Computing BERTScore (this may take a few minutes)...")

for model in results:
    P, R, F1 = bert_score(
        results[model]["gens"],
        results[model]["refs"],
        model_type="bert-base-uncased",   # safest choice on HPC
        lang="en",
        rescale_with_baseline=True,
        verbose=True
    )
    results[model]["bertscore"] = F1.cpu().numpy()

# -----------------------
# SUMMARY STATS (PRINT)
# -----------------------
print("\n================ METRIC SUMMARY ================")

for model in results:
    print(f"\n{model}")
    for k in ["rouge1", "rouge2", "rougeL"]:
        v = np.array(results[model]["rouge"][k])
        print(f"  {k:7s}: {v.mean():.4f} ± {v.std():.4f}")

    b = np.array(results[model]["bertscore"])
    print(f"  bertscore: {b.mean():.4f} ± {b.std():.4f}")

# -----------------------
# AVERAGE SCORE PLOT
# -----------------------
models = list(results.keys())
# metrics = ["rouge1", "rouge2", "rougeL", "bertscore"]
metrics = ["rougeL", "bertscore"]

means = {m: [] for m in models}
stds  = {m: [] for m in models}

for model in models:
    for metric in metrics:
        if metric == "bertscore":
            vals = np.array(results[model]["bertscore"])
        else:
            vals = np.array(results[model]["rouge"][metric])

        means[model].append(vals.mean())
        stds[model].append(vals.std())

# -----------------------
# BAR PLOT (MEAN ± STD)
# -----------------------
x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(9, 5))

for i, model in enumerate(models):
    plt.bar(
        x + (i - 0.5) * width,
        means[model],
        width,
        yerr=stds[model],
        capsize=4,
        label=model
    )

plt.xticks(
    x,
    # ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BERTScore"],
    ["ROUGE-L", "BERTScore"],
    fontsize=11
)
plt.ylabel("Score", fontsize=11)
plt.title("Average Summarization Quality (mean ± std)", fontsize=13)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

out_path = os.path.join(OUT_DIR, "avg_metric_comparison.png")
plt.savefig(out_path, dpi=300)
plt.close()

print(f"\nSaved figure to: {out_path}")
print("Done.")
