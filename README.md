# Sparse Training Pruning

> Regularization-driven sparse training followed by progressive structural pruning for neural networks on CIFAR/ImageNet benchmarks.

## Overview

### What is this?

A complete pipeline that first trains a neural network with a sparsity-inducing regularizer to identify unimportant channels, then structurally removes those channels to produce a smaller, faster model. Unlike one-shot pruning, the regularization phase gives the network time to redistribute importance across channels, resulting in better accuracy after pruning.

### Why use this?

One-shot magnitude pruning often removes channels that the model still needs, causing significant accuracy drops. By training with regularization first, channel importance signals become much cleaner—unimportant channels are driven toward zero while important ones retain their magnitude. This produces pruned models that retain more accuracy at the same compression ratio.

### When to use this?

Use this workflow when:

- You need the best possible accuracy retention after pruning (research benchmarks, production deployment)
- One-shot pruning (L1/L2 magnitude) gives unacceptable accuracy loss
- You're running CIFAR-10/100 or ImageNet experiments with standard architectures
- You want to compare multiple pruning strategies (BN scale, group norm, growing regularization)

**Example use cases:**

- Reproducing DepGraph paper results on CIFAR with ResNet-56, VGG-19, DenseNet-121
- Compressing a model for edge deployment while minimizing accuracy degradation
- Benchmarking different regularization-based pruning methods against one-shot baselines

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.12+ (with CUDA recommended for training speed)
- 4GB+ GPU memory (for CIFAR experiments)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vainf-torch-pruning-sparse-training-pruning.git
cd workflow-vainf-torch-pruning-sparse-training-pruning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full workflow (sparse training + pruning + fine-tuning)
python scripts/run_workflow.py --config config/default.yaml

# Run with a specific experiment config
python scripts/run_workflow.py --config config/cifar10_resnet56.yaml

# Override parameters via CLI
python scripts/run_workflow.py --config config/default.yaml --method slim --speed-up 3.0
```

---

## Project Structure

```
workflow-vainf-torch-pruning-sparse-training-pruning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                          # Experiment configurations
│   ├── default.yaml                 # Default: CIFAR-100 + ResNet-56 + group_sl
│   ├── cifar10_resnet56.yaml        # CIFAR-10 experiment
│   └── cifar100_vgg19.yaml          # VGG-19 with BN scale pruning
├── src/                             # Core library
│   ├── data/                        # Dataset loading & augmentation
│   │   └── dataset.py
│   ├── models/                      # Model registry (CIFAR/ImageNet architectures)
│   │   └── registry.py
│   ├── pruning/                     # Pruning method config & progressive pruning
│   │   ├── methods.py               # Method registry (slim, group_sl, growing_reg, etc.)
│   │   └── progressive.py           # Progressive pruning loop
│   ├── training/                    # Training loops
│   │   └── trainer.py               # Unified train/evaluate with regularization injection
│   └── utils/                       # Config loading & metrics
│       ├── config.py
│       └── metrics.py
├── scripts/                         # Entry points
│   ├── run_workflow.py              # Full end-to-end pipeline
│   ├── pretrain.py                  # Step 1: pretrain base model
│   └── evaluate.py                  # Evaluate a saved checkpoint
└── tests/
    └── test_workflow.py             # Smoke tests
```

**Why this structure?** This is an ML training workflow that has distinct phases (data loading, model creation, pruning configuration, training loops, evaluation). Each concern is separated into its own module under `src/`, with YAML configs in `config/` and CLI entry points in `scripts/`. This mirrors standard ML experiment organization and makes it easy to swap models, datasets, or pruning methods independently.

---

## Configuration

All experiment settings are controlled via YAML config files in `config/`. CLI arguments override config values when provided.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset` | Dataset name (`cifar10`, `cifar100`) | `cifar100` |
| `model` | Architecture name (`resnet56`, `vgg19`, `densenet121`, etc.) | `resnet56` |
| `method` | Pruning method (see below) | `group_sl` |
| `speed_up` | Target FLOPs reduction ratio (e.g., 2.0 = 2x faster) | `2.0` |
| `reg` | Regularization coefficient | `0.0005` |
| `delta_reg` | Regularization increment per epoch (growing_reg only) | `0.0001` |
| `iterative_steps` | Number of progressive pruning steps | `400` |
| `global_pruning` | Enable global (cross-layer) pruning ranking | `false` |
| `sparse_training.epochs` | Epochs for the sparse training phase | `100` |
| `finetuning.epochs` | Epochs for post-pruning fine-tuning | `100` |

### Pruning Methods

| Method | Sparsity Learning | Description |
|--------|:-----------------:|-------------|
| `slim` | Yes | BN scale pruning (Network Slimming). Regularizes BatchNorm gamma toward zero. |
| `group_slim` | Yes | Group Lasso variant of BN scale pruning. |
| `group_sl` | Yes | Group-level sparsity learning with importance-adaptive regularization. |
| `growing_reg` | Yes | Growing regularization that gradually increases reg strength each epoch. |
| `group_norm` | No | Group magnitude pruning without sparsity learning. |
| `l1` | No | L1-norm magnitude pruning (one-shot baseline). |
| `l2` | No | L2-norm magnitude pruning (one-shot baseline). |
| `random` | No | Random importance (baseline for comparison). |
| `fpgm` | No | Filter Pruning via Geometric Median. |

Methods marked "Yes" under Sparsity Learning run a dedicated sparse training phase before pruning.

---

## Detailed Usage

### Step-by-Step Guide

**1. Pretrain a base model** (optional — skip if you already have a checkpoint):

```bash
python scripts/pretrain.py --config config/default.yaml --epochs 200 --lr 0.1
```

**2. Run the full pruning workflow:**

```bash
# With sparsity learning (recommended for best accuracy)
python scripts/run_workflow.py --config config/default.yaml \
    --pretrain-checkpoint run/pretrained_cifar100_resnet56.pth

# Skip sparse training if you have a regularized checkpoint
python scripts/run_workflow.py --config config/default.yaml \
    --sl-restore run/reg_cifar100_resnet56_group_sl.pth
```

**3. Evaluate a checkpoint:**

```bash
python scripts/evaluate.py --checkpoint run/finetuned_cifar100_resnet56_group_sl.pth \
    --config config/default.yaml
```

### Advanced Options

```bash
# Higher compression (3x speed-up)
python scripts/run_workflow.py --config config/default.yaml --speed-up 3.0

# Different pruning method
python scripts/run_workflow.py --config config/default.yaml --method growing_reg --reg 1e-5

# Skip fine-tuning (just prune and evaluate)
python scripts/run_workflow.py --config config/default.yaml --skip-finetune

# Verbose logging (per-iteration loss)
python scripts/run_workflow.py --config config/default.yaml --verbose

# Specify GPU
python scripts/run_workflow.py --config config/default.yaml --device cuda
```

### Workflow Diagram

```
┌──────────────────────────┐
│ 1. Load Dataset & Model  │
└──────────┬───────────────┘
           │
┌──────────▼───────────────┐
│ 2. Configure Pruner      │  Select method: slim, group_sl, growing_reg, ...
└──────────┬───────────────┘
           │
┌──────────▼───────────────┐
│ 3. Sparse Training       │  Train with pruner.regularize(model) in the loop
│    (if sparsity_learning)│  Drives unimportant channels → 0
└──────────┬───────────────┘
           │
┌──────────▼───────────────┐
│ 4. Progressive Pruning   │  Repeatedly call pruner.step() until target speed-up
└──────────┬───────────────┘
           │
┌──────────▼───────────────┐
│ 5. Fine-tune             │  Standard training to recover accuracy
└──────────┬───────────────┘
           │
┌──────────▼───────────────┐
│ 6. Evaluate & Report     │  Report accuracy, FLOPs, parameter reduction
└──────────────────────────┘
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints and docstrings. Format with:

```bash
# Optional: format with black
black src/ scripts/ tests/
```

---

## References

- [Torch-Pruning](https://github.com/VainF/Torch-Pruning) — The underlying structural pruning library
- [DepGraph: Towards Any Structural Pruning](https://arxiv.org/abs/2301.12900) — Core algorithm paper (CVPR 2023)
- [Network Slimming](https://arxiv.org/abs/1708.06519) — BN scale pruning method (ICCV 2017)
- [Growing Regularization](https://arxiv.org/abs/2012.09243) — Growing regularization method

---

## License

This project is provided for educational and research purposes. See the [Torch-Pruning repository](https://github.com/VainF/Torch-Pruning) for the original library license (MIT).
