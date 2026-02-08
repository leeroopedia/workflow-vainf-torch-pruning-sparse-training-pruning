#!/usr/bin/env python3
"""
Run the full sparse training pruning workflow end-to-end.

This script orchestrates the complete pipeline:
  1. Load dataset and model
  2. (Optional) Pretrain the base model
  3. Configure the pruning method
  4. Run sparse training with regularization
  5. Execute progressive pruning
  6. Fine-tune the pruned model
  7. Evaluate and report results

Usage:
    # Run with default config (CIFAR-100, ResNet-56, group_sl)
    python scripts/run_workflow.py --config config/default.yaml

    # Run a specific experiment
    python scripts/run_workflow.py --config config/cifar10_resnet56.yaml

    # Override config values via CLI
    python scripts/run_workflow.py --config config/default.yaml --method slim --speed-up 3.0

    # Skip sparse training if a regularized checkpoint exists
    python scripts/run_workflow.py --config config/default.yaml --sl-restore path/to/checkpoint.pth
"""

import argparse
import logging
import os
import sys

import torch

# Allow running from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import get_dataset, get_dataloaders
from src.models import get_model
from src.pruning import get_pruner, progressive_pruning
from src.training import train_model, evaluate
from src.utils import load_config, measure_model, print_pruning_summary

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
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML config file",
    )
    # Allow CLI overrides of key config values
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--speed-up", type=float, default=None)
    parser.add_argument("--reg", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--pretrain-checkpoint", type=str, default=None,
                        help="Path to pretrained model checkpoint to load")
    parser.add_argument("--sl-restore", type=str, default=None,
                        help="Path to sparse-trained checkpoint (skip sparse training)")
    parser.add_argument("--skip-finetune", action="store_true",
                        help="Skip the fine-tuning phase")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config and apply CLI overrides
    cfg = load_config(args.config)
    if args.model:
        cfg["model"] = args.model
    if args.dataset:
        cfg["dataset"] = args.dataset
    if args.method:
        cfg["method"] = args.method
    if args.speed_up is not None:
        cfg["speed_up"] = args.speed_up
    if args.reg is not None:
        cfg["reg"] = args.reg
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device:
        cfg["device"] = args.device
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.verbose:
        cfg["verbose"] = True

    # Resolve device
    device_str = cfg.get("device", "auto")
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    logger.info("Using device: %s", device)

    # Set seed
    seed = cfg.get("seed")
    if seed is not None:
        torch.manual_seed(seed)
        logger.info("Random seed: %d", seed)

    # ----------------------------------------------------------------
    # Step 1: Load dataset and model
    # ----------------------------------------------------------------
    logger.info("Step 1: Loading dataset and model...")
    num_classes, train_dst, val_dst, input_size = get_dataset(
        cfg["dataset"], data_root=cfg.get("data_root", "data")
    )
    train_loader, test_loader = get_dataloaders(
        train_dst, val_dst, batch_size=cfg.get("batch_size", 128)
    )
    model = get_model(cfg["model"], num_classes=num_classes)

    # Load pretrained checkpoint if provided
    if args.pretrain_checkpoint:
        loaded = torch.load(args.pretrain_checkpoint, map_location="cpu")
        if isinstance(loaded, torch.nn.Module):
            model = loaded
        else:
            model.load_state_dict(loaded)
        logger.info("Loaded pretrained checkpoint: %s", args.pretrain_checkpoint)

    model = model.to(device)
    example_inputs = train_dst[0][0].unsqueeze(0).to(device)

    # Measure baseline
    ori_ops, ori_params = measure_model(model, example_inputs)
    logger.info("Baseline: %.2f M params, %.2f M FLOPs", ori_params / 1e6, ori_ops / 1e6)

    # ----------------------------------------------------------------
    # Step 2: Configure pruning method
    # ----------------------------------------------------------------
    logger.info("Step 2: Configuring pruning method (%s)...", cfg["method"])
    pruner, sparsity_learning = get_pruner(
        model=model,
        example_inputs=example_inputs,
        method=cfg["method"],
        num_classes=num_classes,
        speed_up=cfg.get("speed_up", 2.0),
        iterative_steps=cfg.get("iterative_steps", 400),
        max_pruning_ratio=cfg.get("max_pruning_ratio", 1.0),
        global_pruning=cfg.get("global_pruning", False),
        reg=cfg.get("reg", 5e-4),
        delta_reg=cfg.get("delta_reg", 1e-4),
    )

    output_dir = cfg.get("output_dir", "run")
    os.makedirs(output_dir, exist_ok=True)

    # ----------------------------------------------------------------
    # Step 3: Sparse training with regularization
    # ----------------------------------------------------------------
    if sparsity_learning:
        sl_cfg = cfg.get("sparse_training", {})
        reg_checkpoint = os.path.join(
            output_dir,
            f"reg_{cfg['dataset']}_{cfg['model']}_{cfg['method']}.pth",
        )

        if args.sl_restore:
            logger.info("Step 3: Loading sparse-trained checkpoint: %s", args.sl_restore)
            model.load_state_dict(
                torch.load(args.sl_restore, map_location=device)
            )
        else:
            logger.info("Step 3: Running sparse training phase...")
            train_model(
                model=model,
                train_loader=train_loader,
                test_loader=test_loader,
                epochs=sl_cfg.get("epochs", 100),
                lr=sl_cfg.get("lr", 0.01),
                lr_decay_milestones=sl_cfg.get("lr_decay_milestones", "60,80"),
                lr_decay_gamma=sl_cfg.get("lr_decay_gamma", 0.1),
                weight_decay=cfg.get("weight_decay", 5e-4),
                momentum=cfg.get("momentum", 0.9),
                pruner=pruner,
                save_as=reg_checkpoint,
                save_state_dict_only=True,
                device=device,
                verbose=cfg.get("verbose", False),
            )
            logger.info("Sparse training complete. Loading best checkpoint...")
            model.load_state_dict(torch.load(reg_checkpoint, map_location=device))
    else:
        logger.info("Step 3: Skipped (method '%s' does not use sparsity learning)", cfg["method"])

    # Evaluate before pruning
    ori_acc, ori_loss = evaluate(model, test_loader, device=device)
    logger.info("Pre-pruning accuracy: %.4f", ori_acc)

    # ----------------------------------------------------------------
    # Step 4: Progressive pruning
    # ----------------------------------------------------------------
    logger.info("Step 4: Executing progressive pruning...")
    achieved_speedup = progressive_pruning(
        pruner=pruner,
        model=model,
        speed_up=cfg.get("speed_up", 2.0),
        example_inputs=example_inputs,
    )
    del pruner  # Release pruner resources

    # Measure after pruning
    pruned_ops, pruned_params = measure_model(model, example_inputs)
    pruned_acc, pruned_loss = evaluate(model, test_loader, device=device)

    print_pruning_summary(
        ori_ops, ori_params, pruned_ops, pruned_params, ori_acc, pruned_acc
    )

    # ----------------------------------------------------------------
    # Step 5: Fine-tune pruned model
    # ----------------------------------------------------------------
    finetuned_acc = None
    if not args.skip_finetune:
        logger.info("Step 5: Fine-tuning pruned model...")
        ft_cfg = cfg.get("finetuning", {})
        ft_checkpoint = os.path.join(
            output_dir,
            f"finetuned_{cfg['dataset']}_{cfg['model']}_{cfg['method']}.pth",
        )
        finetuned_acc = train_model(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            epochs=ft_cfg.get("epochs", 100),
            lr=ft_cfg.get("lr", 0.01),
            lr_decay_milestones=ft_cfg.get("lr_decay_milestones", "60,80"),
            lr_decay_gamma=ft_cfg.get("lr_decay_gamma", 0.1),
            weight_decay=cfg.get("weight_decay", 5e-4),
            momentum=cfg.get("momentum", 0.9),
            pruner=None,
            save_as=ft_checkpoint,
            save_state_dict_only=False,  # Save full model (structure changed)
            device=device,
            verbose=cfg.get("verbose", False),
        )
    else:
        logger.info("Step 5: Skipped (--skip-finetune)")

    # ----------------------------------------------------------------
    # Step 6: Final evaluation
    # ----------------------------------------------------------------
    logger.info("Step 6: Final evaluation...")
    final_acc, final_loss = evaluate(model, test_loader, device=device)
    final_ops, final_params = measure_model(model, example_inputs)

    print_pruning_summary(
        ori_ops, ori_params, final_ops, final_params,
        ori_acc, pruned_acc, finetuned_acc=finetuned_acc,
    )

    logger.info("Workflow complete!")


if __name__ == "__main__":
    main()
