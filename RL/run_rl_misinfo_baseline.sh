#!/bin/bash --login
#SBATCH -p gpuA               # v100 GPUs
#SBATCH -G 2                  # 1 GPU
#SBATCH -t 4-0                # Wallclock limit (1-0 is 1 day, 4-0 is the max permitted)
#SBATCH -n 1                  # One Slurm task
#SBATCH -c 24                  # 8 CPU cores available to the host code.
#SBATCH -o logs/rl_baseline_train_%j.out
#SBATCH -e logs/rl_baseline_train_%j.err

                              # Can use up to 12 CPUs with an A100 GPU.
                              # Can use up to 12 CPUs with an L40s GPU.

# Latest version of CUDA
source ~/.bashrc
module load libs/cuda/12.4.1
conda activate open_r1

echo "Job is using $SLURM_GPUS GPU(s) with ID(s) $CUDA_VISIBLE_DEVICES and $SLURM_CPUS_PER_TASK CPU core(s)"
export VLLM_CACHE_ROOT=/xxx/scratch    # <--- TODO: Your path
export OMP_NUM_THREADS=16

#    accelerate launch --config_file recipes/accelerate_configs/zero3_offload.yaml \
#PYTHONPATH=src \
CUDA_VISIBLE_DEVICES=0,1 ACCELERATE_LOG_LEVEL=info \
    accelerate launch --config_file recipes/accelerate_configs/zero3_baseline.yaml \
    --num_processes=2 src/open_r1/grpo.py --config src/open_r1/config_8b_baseline.yaml \
    --vllm_mode colocate --temperature 1