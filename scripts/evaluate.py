#!/usr/bin/env python3
"""
Evaluate a model checkpoint on the test set.

Loads a saved model (full model or state_dict) and reports accuracy, loss,
FLOPs, and parameter count.

Usage:
    python scripts/evaluate.py --checkpoint run/finetuned_cifar100_resnet56_group_sl.pth \\
                               --config config/default.yaml

    python scripts/evaluate.py --checkpoint run/pretrained_cifar10_resnet56.pth \\
                               --dataset cifar10 --model resnet56
"""

import argparse
import logging
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import get_dataset, get_dataloaders
from src.models import get_model
from src.training import evaluate
from src.utils import load_config, measure_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pth)")
    parser.add_argument("--config", type=str, default=None,
                        help="Config file for dataset/model defaults")
    parser.add_argument("--dataset", type=str, default="cifar100")
    parser.add_argument("--model", type=str, default="resnet56")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.config:
        cfg = load_config(args.config)
        dataset_name = cfg.get("dataset", args.dataset)
        model_name = cfg.get("model", args.model)
    else:
        dataset_name = args.dataset
        model_name = args.model

    device_str = args.device
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    # Load dataset
    num_classes, _, val_dst, input_size = get_dataset(dataset_name)
    _, test_loader = get_dataloaders(val_dst, val_dst, batch_size=args.batch_size)

    # Load model
    loaded = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(loaded, nn.Module):
        model = loaded
        logger.info("Loaded full model from %s", args.checkpoint)
    else:
        model = get_model(model_name, num_classes=num_classes)
        model.load_state_dict(loaded)
        logger.info("Loaded state_dict from %s into %s", args.checkpoint, model_name)

    model = model.to(device)
    example_inputs = val_dst[0][0].unsqueeze(0).to(device)

    # Measure
    ops, params = measure_model(model, example_inputs)
    acc, loss = evaluate(model, test_loader, device=device)

    logger.info("=" * 50)
    logger.info("Model: %s", args.checkpoint)
    logger.info("Dataset: %s", dataset_name)
    logger.info("Parameters: %.2f M", params / 1e6)
    logger.info("FLOPs: %.2f M", ops / 1e6)
    logger.info("Accuracy: %.4f (%.2f%%)", acc, acc * 100)
    logger.info("Loss: %.4f", loss)
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
