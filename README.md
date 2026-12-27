# PLASMAS: How Much Collaboration Do You Need in Multi-Agent System?

**PLASMAS** learns task-specific communication topologies for multi-agent systems. It combines supervised initialization with preference alignment to balance task performance and execution cost.

## Archived trained checkpoints (December 2026)

This snapshot includes the recoverable MATH SFT and DPO LoRA weights, both
SFT training corpora, and the original MATH and MMLU-Pro DPO training/validation
pairs. See `checkpoints/manifest.json` for hashes, selection evidence, and known
gaps. MMLU-Pro checkpoint files could not be recovered from the unavailable
original SSD; its data and evaluation reports are retained.

**The archived adapters use Qwen3-4B, not the 1.7B model in the original
from-scratch examples below.** Load the base, merge SFT, then load DPO on that
merged model. Loading DPO directly on an unmodified base is incorrect.

Install Git LFS before cloning; a GitHub source ZIP may contain LFS pointers
instead of weights. In an existing clone, run:

```bash
git lfs install
git lfs pull
python restore_checkpoints.py --verify-only
```

After installing the Python environments described below, download the exact
base revision and restore the archived models into a **new** work directory:

```bash
python download_models.py --model agents \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c
python restore_checkpoints.py --work-dir runs/math-archived
```

Start the Qwen3-4B execution service using the Installation instructions. Then
evaluate the archived DPO, without retraining or regenerating preference pairs:

```bash
CUDA_VISIBLE_DEVICES=0 python pipeline.py test --task-family math \
  --work-dir runs/math-archived --topology-model "$PWD/models/Qwen3-4B" \
  --source data/math/test_anchors_5_delta_levels.json
```

The restoration script verifies weight hashes and refuses to overwrite an
existing run. To train a new DPO from the archived SFT and bundled pairs:

```bash
CUDA_VISIBLE_DEVICES=0 python train_dpo.py \
  --model "$PWD/models/Qwen3-4B" --sft-adapter checkpoints/math/sft \
  --train-pairs data/dpo_pairs/math/dpo_train.jsonl \
  --validation-pairs data/dpo_pairs/math/dpo_validation.jsonl \
  --output-dir runs/math-new-dpo --epochs 10 --lr 1e-6 --beta 0.1 \
  --sft-weight 0.1 --graph-weight 0 --batch-size 1 \
  --gradient-accumulation-steps 16 --seed 57
```

SFT is epoch 8, selected by minimum validation completion loss (0.075661).
DPO is seed 57 / epoch 2 with chosen-response NLL, selected by highest
validation accuracy among the ten recoverable selected adapters: 74.2% on
100 validation questions with five correlated execution repeats. This is not
a new test result or a claim about unavailable historical checkpoints.
`provenance/math/` retains all ten selection reports and training configuration.
The frozen preference pairs were generated using an earlier, subsequently lost
SFT model; this SFT was retrained in November. Optimizer states are not included.
Historical provenance files retain original paths as evidence; those paths are
not needed by the restoration commands.

See `ARCHIVE_VALIDATION.json` for checks performed on this snapshot. Base model
weights require a separate download; full GPU inference has not been rerun here.

## Installation

Clone this repository into `PLASMAS/`, or download and extract its ZIP there. Use Linux, Python 3.11, and CUDA-capable GPUs for training and serving.

```bash
cd PLASMAS
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Install the model server in a separate environment.
python3.11 -m venv .venv-vllm
.venv-vllm/bin/python -m pip install -r requirements-serving.txt

# Download Qwen3-1.7B and Qwen3-4B into models/.
python download_models.py
python check_setup.py --models
```

Run commands from the repository root. In each new training terminal, activate `.venv`. The examples allocate GPU 0 to training, GPU 1 to execution agents, and GPU 2 to topology serving; adjust these indices to your hardware.

Start the execution-agent service in a separate terminal and leave it running:

```bash
CUDA_VISIBLE_DEVICES=1 .venv-vllm/bin/vllm serve "$PWD/models/Qwen3-4B" \
  --served-model-name qwen3-4b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 32768
```

## Quick Start

The example below runs MATH. Training data and the fixed 400-question benchmark are included.

### 1. Data Generation

Use the bundled training data:

```bash
export TRAIN_DATA="$PWD/data/math/math_train_1000x12_avg5.json"
```

Or generate a new corpus from raw MATH parquet files (`<category>/train-*.parquet`):

```bash
python generate_data.py train --task-family math \
  --input-dir /path/to/MATH --output-dir generated/math

export TRAIN_DATA="$PWD/generated/math/train_1000x12_avg5.json"
```

To rebuild the included 400-question benchmark:

```bash
python generate_data.py rebuild400 --output-dir generated/benchmark400
```

### 2. Phase 1: Supervised Initialization

```bash
CUDA_VISIBLE_DEVICES=0 python pipeline.py sft \
  --task-family math --data "$TRAIN_DATA"
```

The selected adapter is saved to `runs/math/sft/best/`.

### 3. Phase 2: Preference Alignment

After Phase 1, serve its adapter in another terminal:

```bash
CUDA_VISIBLE_DEVICES=2 .venv-vllm/bin/vllm serve "$PWD/models/Qwen3-1.7B" \
  --served-model-name topology-base --host 127.0.0.1 --port 8110 \
  --enable-lora --max-lora-rank 16 \
  --lora-modules sft-refresh="$PWD/runs/math/sft/best" \
  --dtype bfloat16 --max-model-len 4096
```

Back in the training terminal, use the same `TRAIN_DATA` as Phase 1:

```bash
python check_setup.py --services
python pipeline.py refresh --task-family math --data "$TRAIN_DATA"
python pipeline.py score-refresh --task-family math
python pipeline.py pairs --task-family math
CUDA_VISIBLE_DEVICES=0 python pipeline.py dpo --task-family math
```

### 4. Test

Select a checkpoint on the validation set, then evaluate:

```bash
CUDA_VISIBLE_DEVICES=0 python pipeline.py validation --task-family math

# MATH-5000
CUDA_VISIBLE_DEVICES=0 python pipeline.py test --task-family math \
  --source data/math/test_anchors_5_delta_levels.json

# 400-question topology sensitivity benchmark
CUDA_VISIBLE_DEVICES=0 python pipeline.py benchmark400 --task-family math
```

Results:

- `runs/math/validation/selection.json`
- `runs/math/test/selected/report.json`
- `runs/math/benchmark400/selected/sensitivity.json`

## MMLU-Pro

Use the bundled corpus:

```bash
export TRAIN_DATA="$PWD/data/mmlu_pro/non_math/mmlu_pro_train_1000x12_avg5.json"
```

Or generate a new one:

```bash
python generate_data.py prepare-mmlu --task-family mmlu_pro \
  --output-dir generated/mmlu_pro
python generate_data.py train --task-family mmlu_pro \
  --input-dir generated/mmlu_pro/non_math --output-dir generated/mmlu_train

export TRAIN_DATA="$PWD/generated/mmlu_train/train_1000x12_avg5.json"
```

Follow Phases 1 and 2 with `--task-family mmlu_pro`. Restart the topology service with `runs/mmlu_pro/sft/best` as its `sft-refresh` adapter. Then evaluate on the local heldout split:

```bash
CUDA_VISIBLE_DEVICES=0 python pipeline.py validation --task-family mmlu_pro
CUDA_VISIBLE_DEVICES=0 python pipeline.py test --task-family mmlu_pro \
  --source data/mmlu_pro/non_math/heldout.json
```

Results are saved under `runs/mmlu_pro/`.
