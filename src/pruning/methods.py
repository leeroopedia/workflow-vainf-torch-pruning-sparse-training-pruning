"""Pruning method registry mapping method names to Torch-Pruning pruner classes.

Each method configures an importance estimator and a pruner class. Methods that
set ``sparsity_learning=True`` require a sparse training phase before pruning.

Supported methods:
    - random: Random channel importance (baseline).
    - l1: L1-norm magnitude pruning.
    - l2: L2-norm magnitude pruning.
    - fpgm: Filter Pruning via Geometric Median.
    - slim: BN scale pruning (Network Slimming), with sparsity learning.
    - group_slim: Group Lasso variant of BN scale pruning, with sparsity learning.
    - group_norm: Group-level magnitude pruning (no sparsity learning).
    - group_sl: Group-level sparsity learning with GroupNormPruner.
    - growing_reg: Growing regularization pruning, with sparsity learning.
"""

import logging
from functools import partial
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch_pruning as tp

logger = logging.getLogger(__name__)

PRUNING_METHODS = [
    "random", "l1", "l2", "fpgm",
    "slim", "group_slim",
    "group_norm", "group_sl",
    "growing_reg",
]


def get_pruner(
    model: nn.Module,
    example_inputs: torch.Tensor,
    method: str,
    num_classes: int,
    speed_up: float = 2.0,
    iterative_steps: int = 400,
    max_pruning_ratio: float = 1.0,
    global_pruning: bool = False,
    reg: float = 5e-4,
    delta_reg: float = 1e-4,
) -> Tuple[tp.pruner.BasePruner, bool]:
    """Create a pruner based on the specified method.

    Args:
        model: The model to prune.
        example_inputs: Dummy input tensor for dependency graph tracing.
        method: Pruning method name (see PRUNING_METHODS).
        num_classes: Number of output classes (to identify ignored layers).
        speed_up: Target FLOPs speed-up ratio.
        iterative_steps: Number of progressive pruning steps.
        max_pruning_ratio: Maximum pruning ratio per layer.
        global_pruning: Enable global (cross-layer) pruning ranking.
        reg: Regularization coefficient.
        delta_reg: Regularization increment per epoch (for growing_reg).

    Returns:
        Tuple of (pruner, sparsity_learning) where sparsity_learning indicates
        whether sparse training is required before pruning.

    Raises:
        ValueError: If the method is not supported.
    """
    if method not in PRUNING_METHODS:
        raise ValueError(f"Unknown method: {method}. Choose from: {PRUNING_METHODS}")

    sparsity_learning = False

    if method == "random":
        imp = tp.importance.RandomImportance()
        pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=global_pruning)
    elif method == "l1":
        imp = tp.importance.MagnitudeImportance(p=1)
        pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=global_pruning)
    elif method == "l2":
        imp = tp.importance.MagnitudeImportance(p=2)
        pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=global_pruning)
    elif method == "fpgm":
        imp = tp.importance.FPGMImportance(p=2)
        pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=global_pruning)
    elif method == "slim":
        sparsity_learning = True
        imp = tp.importance.BNScaleImportance()
        pruner_entry = partial(
            tp.pruner.BNScalePruner, reg=reg, global_pruning=global_pruning
        )
    elif method == "group_slim":
        sparsity_learning = True
        imp = tp.importance.BNScaleImportance()
        pruner_entry = partial(
            tp.pruner.BNScalePruner, reg=reg, global_pruning=global_pruning, group_lasso=True
        )
    elif method == "group_norm":
        imp = tp.importance.GroupMagnitudeImportance(p=2)
        pruner_entry = partial(tp.pruner.GroupNormPruner, global_pruning=global_pruning)
    elif method == "group_sl":
        sparsity_learning = True
        imp = tp.importance.GroupMagnitudeImportance(p=2, normalizer="max")
        pruner_entry = partial(
            tp.pruner.GroupNormPruner, reg=reg, global_pruning=global_pruning
        )
    elif method == "growing_reg":
        sparsity_learning = True
        imp = tp.importance.GroupMagnitudeImportance(p=2)
        pruner_entry = partial(
            tp.pruner.GrowingRegPruner, reg=reg, delta_reg=delta_reg,
            global_pruning=global_pruning,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    # Identify output layers to ignore (classification head)
    ignored_layers = []
    for m in model.modules():
        if isinstance(m, nn.Linear) and m.out_features == num_classes:
            ignored_layers.append(m)
        elif isinstance(m, nn.modules.conv._ConvNd) and m.out_channels == num_classes:
            ignored_layers.append(m)

    pruner = pruner_entry(
        model,
        example_inputs,
        importance=imp,
        iterative_steps=iterative_steps,
        pruning_ratio=1.0,
        max_pruning_ratio=max_pruning_ratio,
        ignored_layers=ignored_layers,
    )

    logger.info(
        "Created pruner: method=%s, sparsity_learning=%s, global=%s, reg=%s",
        method, sparsity_learning, global_pruning, reg,
    )

    return pruner, sparsity_learning
