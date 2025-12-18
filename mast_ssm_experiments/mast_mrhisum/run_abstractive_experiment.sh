#!/bin/bash
#SBATCH --job-name=mast_abs_%x
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/abstractive_%j.log

MODEL=$1

export PYTHONUNBUFFERED=1


timestamp() {
  date +"[%Y-%m-%d %H:%M:%S]"
}

echo "=========================================================================="
echo "$(timestamp) Running MAST abstractive portion for model: $MODEL"
echo "=========================================================================="

echo "setting up environment........"

module purge

source /fs/clip-projects/rlab-ugrad/ekurella/miniconda3/etc/profile.d/conda.sh
conda activate mast_aux

# echo "building pseudo pairs from most important frames......."
# python scripts/01_build_pseudo_pairs.py $MODEL

# echo "running train_abstractive.py........"
# python abstractive/train_abstractive.py $MODEL

echo "running infer_and_eval_abstractive.py........"
python abstractive/infer_and_eval_abstractive.py $MODEL

echo "computing metrics for models......"
python compare_models.py
