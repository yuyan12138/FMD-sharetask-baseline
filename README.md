# Part 1: Reasoning Data Construction

This module focuses on constructing the reasoning data (Chain-of-Thought) by leveraging external LLM APIs (e.g., DeepSeek, GPT). Please check the folder named **reasoning**.

## 1. Configuration

Before running the generation scripts, you must configure your API credentials.

1. Open `call_llm.py`.
2. Locate the API key configuration section.
3. Enter your valid API key (DeepSeek or OpenAI).

## 2. Generate Chain-of-Thought (CoT) Data

Run the following commands in order to generate the reasoning paths for each dataset split. These scripts will read the original JSON files and append the generated CoT rationales.

Generate for SFT Data:
```
python cot_build.py --dataset misinfo_SFT
```

Generate for RL Data:
```
python cot_build.py --dataset misinfo_RL
```
Generate for Test Data:
```
python cot_build.py --dataset misinfo_test
```

Upon successful execution of the commands above, the following files will be generated in your directory: **misinfo_SFT_train_with_CoT.json**, **misinfo_RL_train_with_CoT.json**, **misinfo_test_train_with_CoT.json**. These files contain the original data augmented with the generated reasoning paths and will be used for the subsequent SFT and RL stages.

## 3. Verification & Regeneration

After generating the initial Chain-of-Thought (CoT) data, it is crucial to verify that the generated reasoning leads to the correct ground truth label. This step identifies instances where the model's reasoning produced an incorrect conclusion and regenerates them to ensure high-quality training data.

This step is performed using the `check-regeneration.ipynb`.

1.  Open `check-regeneration.ipynb` and input your valid API key.

2.  Execute all cells in the notebook. The script will sequentially process the SFT, RL, and Test datasets. 

Upon completion, a new directory named `misinfo_Check/` will be created. This directory will contain the cleaned and verified datasets: **misinfo_SFT_train_with_CoT_FINAL.json**, **misinfo_RL_train_with_CoT_FINAL.json**, **misinfo_test_train_with_CoT_FINAL.json**..

## 4. Format Conversion & Final Preparation

The final step in the data construction pipeline converts the verified Chain-of-Thought data into the specific formats required for the subsequent training stages. This process ensures compatibility with **LLaMA Factory** (for SFT) and **OpenR1** (for RL).

1. Execute all cells in `convert-format.ipynb`. 

2. Upon completion, a new directory named `processed_data_final` will be generated and include the following files: `misinfo_sft_train.json`, `misinfo_sft_test.json`, `misinfo_rl_train.json`, `misinfo_rl_test.json`. These files are the direct inputs for Part 2 (SFT) and Part 3 (RL).


# Part 2: Supervised Fine-Tuning(SFT) via LlamaFactory

This section details how to perform Supervised Fine-Tuning (SFT) using the **LLaMA-Factory** framework. We provide a step-by-step guide to setting up the environment, registering the dataset, and launching the training process.

## Step 1: Environment Setup

First, you need to clone the LLaMA-Factory repository and set up a dedicated virtual environment.

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/hiyouga/LlamaFactory.git
    cd LLaMA-Factory
    ```

2.  **Create and Activate Virtual Environment:**
    We recommend using Conda to manage the environment.
    ```bash
    conda create -n llama_factory python=3.10
    conda activate llama_factory
    ```

3.  **Install Dependencies:**
    Install the required packages for LLaMA-Factory.
    ```bash
    pip install -e .[metrics]
    ```

## Step 2: Data Preparation & Registration

You need to import the data generated in Part 1 (`misinfo_sft_train.json` and `misinfo_sft_test.json`) into the LLaMA-Factory data directory.

1.  **Upload Data Files:**
    Copy your generated datasets `misinfo_sft_train.json` and `misinfo_sft_test.json` from Part 1 into the `LLaMA-Factory/data/` folder.

2.  **Register Datasets:**
    You must tell LLaMA-Factory about these new files. Open the `dataset_info.json` file located in the `LLaMA-Factory/data/` directory and append the following configuration to the JSON object:

    ```json
    "baseline-sft-train": {
      "file_name": "misinfo_sft_train.json"
    },
    "baseline-sft-test": {
      "file_name": "misinfo_sft_test.json"
    },
    ```

## Step 3: Configuration Setup

We provide specific configuration files to reproduce our SFT results. These need to be placed in the correct directories within LLaMA-Factory.

1.  **Upload Training Config:**
    Copy the provided `baseline_sft_config.yaml` file to the `LLaMA-Factory/examples/train_full/` directory.

2.  **Upload Execution Script:**
    Copy the provided `run_sft_misinfo_baseline.sh` script to the **root** `LLaMA-Factory/` directory.

## Step 4: Run SFT Training

Before launching the training, you **must** configure the execution script to match your server environment.

### 1. Configure the Script
Open `run_sft_misinfo_baseline.sh` and modify the lines marked with `# TODO`

### 2. Launch Training
Once the script is configured, start the training process by:
```bash
bash run_sft_misinfo_baseline.sh
```

## Step 5: Model Inference (Testing)

After the SFT training is complete, the model checkpoints will be saved in the `saves/qwen3-8b/full/misinfo_sft_baseline` directory. You can now use the built-in VLLM inference script to test the model on the test set.

**Run the following command from the `LLaMA-Factory/` root directory:**

```bash
python scripts/vllm_infer.py \
    --model_name_or_path /your/absolute/path/to/LLaMA-Factory/saves/qwen3-8b/full/misinfo_sft_baseline/checkpoint-x \
    --template qwen3 \
    --dataset baseline-sft-test \
    --save_name predicts/test-sft-misinfo-baseline.json
```

**Important Notes:**
**Path Replacement:** You must replace /your/absolute/path/to/.../checkpoint-x with the actual absolute path to your best checkpoint folder (e.g., checkpoint-10 or checkpoint-20) generated during training.

**Output:** The model's predictions will be saved to the `LLaMA-Factory/predicts/` directory in a file named `test-sft-misinfo-baseline.json`.


# Part 3: Reinforcement Learning (RL) via Open-R1

This section details the final stage of the pipeline: Reinforcement Learning training using the **OpenR1** framework. This stage requires a specific environment setup to support `vLLM` and `Flash Attention`.

## Step 1: Environment Setup

The RL training relies on specific library versions. Please follow these steps strictly to avoid dependency conflicts.

### 1. Create Virtual Environment

```bash
# Create a new conda environment
conda create -n open_r1 python=3.10
conda activate open_r1
```

### 2. Load System Modules
Load the CUDA module required for compilation (CUDA 12.4 is recommended).
```
module load libs/cuda/12.4.1
```

### 3. Install Key Dependencies
Install the specific versions of PyTorch and core libraries:
```
# Install PyTorch (CUDA 12.4)
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Install HuggingFace and DeepSpeed ecosystem
pip install transformers==4.55.0 accelerate==1.7.0 trl==0.21.0 deepspeed==0.16.9
```

### 4. Install Flash Attention
If a direct pip install fails, you may need to download the pre-compiled wheel (.whl) file corresponding to your Python and CUDA version from the Flash Attention Releases.
```
pip install flash-attn==2.7.4.post1
```

### 5. Install Remaining Libraries

```
pip install vllm==0.8.5.post1
pip install math-verify==0.8.0 latex2sympy2_extended==1.10.2
pip install wandb==0.20.1
```

## Step 2: Data Preparation

1. Locate the Data Directory: Ensure a `data` folder exists in your open-r1 root directory. If not, create it.

2. Upload Data: Copy the `misinfo_rl_train.json` file (generated in Part 1) into the `open-r1/data/` folder.

## Step 3: Configuration

You must place the provided configuration files into the specific directories within the open-r1 codebase.

1. **Upload Training Config**
Upload the provided `config_8b_baseline.yaml` to the `open-r1/src/open_r1/` folder. Modify the lines marked with `# TODO`.

2. **Upload Accelerator Config**
Upload the provided `zero3_baseline.yaml` to the `open-r1/recipes/accelerate_configs/` folder. 

3. **Upload Execution Script**
Move the provided `run_rl_misinfo_baseline.sh` script to the root of the `open-r1/` directory. Modify the lines marked with `# TODO`.


## Step 4: Run RL Training
Before submitting the job, you must verify the paths in the execution script.

Use `sbatch` to submit the training job to the cluster.
```
sbatch run_rl_misinfo_baseline.sh
```

## Step 5: RL Model Inference (Testing)

Since OpenR1 does not currently provide a built-in inference script, we utilize the **LLaMA-Factory** inference engine to evaluate the RL-trained model.

1. Navigate back to LLaMA-Factory: You need to switch from the `open-r1` directory back to your `LLaMA-Factory` directory. Also switch to the virtual environment of `LLaMA-Factory`.

2. Run the following command from the `LLaMA-Factory/` root directory:

```bash
python scripts/vllm_infer.py \
    --model_name_or_path /your/absolute/path/to/open-r1/save/Qwen3-8B-OpenR1-misinfo/checkpoint-x \
    --template qwen3 \
    --dataset baseline-sft-test \
    --save_name predicts/test-rl-misinfo-baseline.json
```

