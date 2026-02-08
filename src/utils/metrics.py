"""Model measurement utilities: FLOPs, parameters, and pruning summaries."""

import logging
from typing import Tuple

import torch
import torch.nn as nn
import torch_pruning as tp

logger = logging.getLogger(__name__)


def measure_model(
    model: nn.Module, example_inputs: torch.Tensor
) -> Tuple[float, int]:
    """Measure FLOPs and parameter count of a model.

    Args:
        model: Model to measure.
        example_inputs: Dummy input tensor for forward pass tracing.

    Returns:
        Tuple of (flops, num_params).
    """
    model.eval()
    ops, params = tp.utils.count_ops_and_params(model, example_inputs=example_inputs)
    return ops, params


def print_pruning_summary(
    ori_ops: float,
    ori_params: int,
    pruned_ops: float,
    pruned_params: int,
    ori_acc: float,
    pruned_acc: float,
    finetuned_acc: float = None,
) -> None:
    """Log a human-readable summary of pruning results.

    Args:
        ori_ops: Original model FLOPs.
        ori_params: Original model parameters.
        pruned_ops: Pruned model FLOPs.
        pruned_params: Pruned model parameters.
        ori_acc: Original model accuracy.
        pruned_acc: Accuracy after pruning (before fine-tuning).
        finetuned_acc: Accuracy after fine-tuning (optional).
    """
    logger.info("=" * 60)
    logger.info("PRUNING SUMMARY")
    logger.info("=" * 60)
    logger.info(
        "Parameters: %.2f M -> %.2f M (%.1f%% of original)",
        ori_params / 1e6, pruned_params / 1e6, pruned_params / ori_params * 100,
    )
    logger.info(
        "FLOPs: %.2f M -> %.2f M (%.1f%% of original, %.2fx speed-up)",
        ori_ops / 1e6, pruned_ops / 1e6,
        pruned_ops / ori_ops * 100, ori_ops / pruned_ops,
    )
    logger.info(
        "Accuracy: %.2f%% -> %.2f%% (after pruning)",
        ori_acc * 100, pruned_acc * 100,
    )
    if finetuned_acc is not None:
        logger.info(
            "Accuracy: %.2f%% -> %.2f%% (after fine-tuning)",
            ori_acc * 100, finetuned_acc * 100,
        )
    logger.info("=" * 60)
