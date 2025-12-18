#!/bin/bash
#SBATCH --job-name=mast_ext_%x
#SBATCH --partition=scavenger
#SBATCH --account=scavenger
#SBATCH --qos=scavenger
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/extractive_%j.log

MODEL=$1

export PYTHONUNBUFFERED=1

timestamp() {
  date +"[%Y-%m-%d %H:%M:%S]"
}


echo "=========================================================================="
echo "$(timestamp) Running MAST extractive portion for model: $MODEL"
echo "=========================================================================="

echo "setting up environment........"

module purge
module load cuda/12.8.1
module load gcc/11.2.0

source /fs/clip-projects/rlab-ugrad/ekurella/miniconda3/etc/profile.d/conda.sh
conda activate mamba_mast

export PYTHONPATH=/nfshomes/ekurella/.local/lib/python3.10/site-packages:$PYTHONPATH

# python - <<EOF
# import sys, mamba_ssm
# print("mamba_ssm FOUND at:", mamba_ssm.__file__)
# print("sys.path includes user site:", any("site-packages" in p and "local" in p for p in sys.path))
# EOF


export CC=$(which gcc)
export CXX=$(which g++)
export USE_NINJA=1

echo "running train_extractive.py........"
python train_extractive.py $MODEL

echo "run infer_extractive.py on all videos in train set......."
python infer_extractive.py $MODEL train

echo "run infer_extractive.py on all videos in val set......."
python infer_extractive.py $MODEL val


