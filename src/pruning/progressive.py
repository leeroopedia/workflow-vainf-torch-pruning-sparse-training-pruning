"""Progressive pruning: iteratively prune until a target FLOPs speed-up is reached.

This module implements the core pruning loop that repeatedly calls ``pruner.step()``
and recomputes FLOPs until the desired speed-up ratio is achieved.
"""

import logging

import torch
import torch.nn as nn
import torch_pruning as tp

logger = logging.getLogger(__name__)


def progressive_pruning(
    pruner: tp.pruner.BasePruner,
    model: nn.Module,
    speed_up: float,
    example_inputs: torch.Tensor,
) -> float:
    """Progressively prune a model until the target speed-up is reached.

    Each call to ``pruner.step()`` removes a small fraction of channels based
    on the importance scores. The loop continues until:
    - The actual FLOPs reduction reaches the target ``speed_up``, or
    - The pruner exhausts its configured ``iterative_steps``.

    Args:
        pruner: A configured Torch-Pruning pruner instance.
        model: The model to prune (modified in-place).
        speed_up: Target FLOPs reduction ratio (e.g., 2.0 for 2x fewer FLOPs).
        example_inputs: Dummy input tensor for FLOPs measurement.

    Returns:
        The achieved speed-up ratio.
    """
    model.eval()
    base_ops, _ = tp.utils.count_ops_and_params(model, example_inputs=example_inputs)
    current_speed_up = 1.0

    logger.info("Starting progressive pruning (target: %.2fx speed-up)", speed_up)
    logger.info("Baseline FLOPs: %.2f M", base_ops / 1e6)

    while current_speed_up < speed_up:
        pruner.step()
        pruned_ops, _ = tp.utils.count_ops_and_params(model, example_inputs=example_inputs)
        current_speed_up = float(base_ops) / pruned_ops

        if pruner.current_step == pruner.iterative_steps:
            logger.info(
                "Reached max iterative steps (%d). Achieved %.2fx speed-up.",
                pruner.iterative_steps, current_speed_up,
            )
            break

    logger.info(
        "Progressive pruning complete: %.2fx speed-up (%.2f M FLOPs)",
        current_speed_up, pruned_ops / 1e6,
    )
    return current_speed_up
