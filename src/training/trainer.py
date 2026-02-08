"""Training and evaluation functions.

Provides a unified ``train_model`` function that handles:
- Standard pretraining (pruner=None)
- Sparse training with regularization (pruner is a regularization-based pruner)
- Fine-tuning of pruned models (pruner=None, save_state_dict_only=False)

The regularization call ``pruner.regularize(model)`` is injected between
``loss.backward()`` and ``optimizer.step()`` to modify gradients in-place,
driving unimportant channels toward zero.
"""

import logging
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import torch_pruning as tp

logger = logging.getLogger(__name__)


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Tuple[float, float]:
    """Evaluate model accuracy and loss on a test set.

    Args:
        model: Model to evaluate.
        test_loader: DataLoader for the test/validation set.
        device: Target device. Defaults to CUDA if available.

    Returns:
        Tuple of (accuracy, average_loss).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += F.cross_entropy(output, target, reduction="sum").item()
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += len(target)

    accuracy = correct / total
    avg_loss = total_loss / total
    return accuracy, avg_loss


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    lr_decay_milestones: str = "60,80",
    lr_decay_gamma: float = 0.1,
    weight_decay: float = 5e-4,
    momentum: float = 0.9,
    pruner: Optional[tp.pruner.BasePruner] = None,
    save_as: Optional[str] = None,
    save_state_dict_only: bool = True,
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> float:
    """Train a model with optional regularization for sparse training.

    When ``pruner`` is provided, weight decay is disabled (regularization is
    handled by the pruner) and ``pruner.regularize(model)`` is called after
    each ``loss.backward()`` to inject sparsity-inducing gradient modifications.

    For GrowingRegPruner, ``pruner.update_reg()`` is called at the end of each
    epoch to increase regularization strength.

    Args:
        model: Model to train.
        train_loader: Training data loader.
        test_loader: Validation data loader.
        epochs: Number of training epochs.
        lr: Initial learning rate.
        lr_decay_milestones: Comma-separated epoch milestones for LR decay.
        lr_decay_gamma: LR decay factor at each milestone.
        weight_decay: Weight decay coefficient (disabled when pruner is active).
        momentum: SGD momentum.
        pruner: Optional pruner for sparse training regularization.
        save_as: Path to save the best checkpoint. If None, no saving.
        save_state_dict_only: If True, save only state_dict; otherwise save
            the full model (needed after structural pruning).
        device: Target device. Defaults to CUDA if available.
        verbose: Log training loss every 10 iterations.

    Returns:
        Best validation accuracy achieved during training.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Disable weight_decay when pruner handles regularization
    effective_wd = weight_decay if pruner is None else 0.0

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=effective_wd,
    )

    milestones = [int(ms) for ms in lr_decay_milestones.split(",")]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=milestones, gamma=lr_decay_gamma
    )

    model.to(device)
    best_acc = -1.0

    phase = "sparse training" if pruner is not None else "training"
    logger.info("Starting %s for %d epochs (lr=%.4f)", phase, epochs, lr)

    for epoch in range(epochs):
        model.train()

        for i, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.cross_entropy(output, target)
            loss.backward()

            # Inject sparsity regularization after backward pass
            if pruner is not None:
                pruner.regularize(model)

            optimizer.step()

            if verbose and i % 10 == 0:
                logger.info(
                    "Epoch %d/%d, iter %d/%d, loss=%.4f, lr=%.4f",
                    epoch, epochs, i, len(train_loader),
                    loss.item(), optimizer.param_groups[0]["lr"],
                )

        # Growing regularization: increase reg strength each epoch
        if pruner is not None and isinstance(pruner, tp.pruner.GrowingRegPruner):
            pruner.update_reg()

        # Evaluate
        model.eval()
        acc, val_loss = evaluate(model, test_loader, device=device)
        logger.info(
            "Epoch %d/%d: acc=%.4f, val_loss=%.4f, lr=%.4f",
            epoch, epochs, acc, val_loss, optimizer.param_groups[0]["lr"],
        )

        # Save best checkpoint
        if acc > best_acc and save_as is not None:
            os.makedirs(os.path.dirname(save_as), exist_ok=True)
            if save_state_dict_only:
                torch.save(model.state_dict(), save_as)
            else:
                torch.save(model, save_as)
            best_acc = acc
            logger.info("Saved best checkpoint (acc=%.4f) to %s", acc, save_as)
        elif acc > best_acc:
            best_acc = acc

        scheduler.step()

    logger.info("Best accuracy: %.4f", best_acc)
    return best_acc
