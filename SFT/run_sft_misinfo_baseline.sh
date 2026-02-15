#!/bin/bash --login
#SBATCH -p gpuA               # v100 GPUs
#SBATCH -G 2                  # 1 GPU
#SBATCH -t 4-0                # Wallclock limit (1-0 is 1 day, 4-0 is the max permitted)
#SBATCH -n 1                  # One Slurm task
#SBATCH -c 24                  # 8 CPU cores available to the host code.
#SBATCH --job-name=sft_misinfo
#SBATCH --output=logs/sft_misinfo_%j.log

                              # Can use up to 12 CPUs with an A100 GPU.
                              # Can use up to 12 CPUs with an L40s GPU.

# Latest version of CUDA
source ~/.bashrc

module load cuda/12.6.2  # <--- TODO: Change this to your system's CUDA version!
conda activate llama_factory

cd ~/scratch/workspace/LLaMA-Factory  # <--- TODO: Change this to your LLaMA-Factory path!


echo "Job is using $SLURM_GPUS GPU(s) with ID(s) $CUDA_VISIBLE_DEVICES and $SLURM_CPUS_PER_TASK CPU core(s)"

export DISABLE_VERSION_CHECK=1

CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train examples/train_full/baseline_sft_config.yaml