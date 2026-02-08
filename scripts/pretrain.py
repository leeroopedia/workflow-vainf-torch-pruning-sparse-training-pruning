#!/usr/bin/env python3
"""
Pretrain a base model on CIFAR-10 or CIFAR-100.

This is Step 1 of the sparse training pruning workflow. It trains a model
from scratch and saves a checkpoint for subsequent pruning.

Usage:
    python scripts/pretrain.py --config config/default.yaml
    python scripts/pretrain.py --config config/default.yaml --model vgg19 --dataset cifar100
"""

import argparse
import logging
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import get_dataset, get_dataloaders
from src.models import get_model
from src.training import train_model, evaluate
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
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # CLI overrides
    if args.model:
        cfg["model"] = args.model
    if args.dataset:
        cfg["dataset"] = args.dataset
    if args.device:
        cfg["device"] = args.device
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size

    # Resolve training params (from finetuning section defaults)
    epochs = args.epochs or cfg.get("finetuning", {}).get("epochs", 200)
    lr = args.lr or cfg.get("finetuning", {}).get("lr", 0.1)
    lr_milestones = cfg.get("finetuning", {}).get("lr_decay_milestones", "60,80")

    device_str = cfg.get("device", "auto")
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    if cfg.get("seed") is not None:
        torch.manual_seed(cfg["seed"])

    # Load data and model
    num_classes, train_dst, val_dst, input_size = get_dataset(
        cfg["dataset"], data_root=cfg.get("data_root", "data")
    )
    train_loader, test_loader = get_dataloaders(
        train_dst, val_dst, batch_size=cfg.get("batch_size", 128)
    )
    model = get_model(cfg["model"], num_classes=num_classes)
    model = model.to(device)

    example_inputs = train_dst[0][0].unsqueeze(0).to(device)
    ops, params = measure_model(model, example_inputs)
    logger.info("Model: %s | Params: %.2f M | FLOPs: %.2f M", cfg["model"], params / 1e6, ops / 1e6)

    output_dir = cfg.get("output_dir", "run")
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"pretrained_{cfg['dataset']}_{cfg['model']}.pth")

    train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=epochs,
        lr=lr,
        lr_decay_milestones=lr_milestones,
        weight_decay=cfg.get("weight_decay", 5e-4),
        momentum=cfg.get("momentum", 0.9),
        save_as=save_path,
        save_state_dict_only=True,
        device=device,
        verbose=args.verbose,
    )

    # Final eval
    acc, loss = evaluate(model, test_loader, device=device)
    logger.info("Pretraining complete: acc=%.4f, saved to %s", acc, save_path)


if __name__ == "__main__":
    main()
