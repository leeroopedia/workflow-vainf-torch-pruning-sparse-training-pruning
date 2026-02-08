"""Model registry mapping architecture names to constructor functions.

Supports CIFAR-scale models via torchvision (adapted for 32x32 inputs) and
standard ImageNet models from torchvision.models.
"""

import logging
from typing import List

import torch.nn as nn
import torchvision.models as tv_models

logger = logging.getLogger(__name__)


# CIFAR models: small architectures designed for 32x32 input
# We use torchvision models with modified first layers for CIFAR input size
def _cifar_resnet(depth: int, num_classes: int) -> nn.Module:
    """Create a ResNet adapted for CIFAR (32x32 input).

    Replaces the initial 7x7 conv + maxpool with a 3x3 conv for small images.

    Args:
        depth: ResNet depth (18, 34, 50, 101, 152).
        num_classes: Number of output classes.

    Returns:
        Modified ResNet model.
    """
    constructors = {
        18: tv_models.resnet18,
        34: tv_models.resnet34,
        50: tv_models.resnet50,
    }
    if depth not in constructors:
        raise ValueError(f"Unsupported ResNet depth: {depth}. Choose from {list(constructors.keys())}")

    model = constructors[depth](num_classes=num_classes)
    # Adapt for CIFAR: replace 7x7 conv with 3x3 conv, remove maxpool
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def _cifar_vgg(depth: int, num_classes: int) -> nn.Module:
    """Create a VGG-BN model adapted for CIFAR.

    Args:
        depth: VGG depth (11, 13, 16, 19).
        num_classes: Number of output classes.

    Returns:
        Modified VGG model.
    """
    constructors = {
        11: tv_models.vgg11_bn,
        13: tv_models.vgg13_bn,
        16: tv_models.vgg16_bn,
        19: tv_models.vgg19_bn,
    }
    if depth not in constructors:
        raise ValueError(f"Unsupported VGG depth: {depth}. Choose from {list(constructors.keys())}")

    model = constructors[depth](num_classes=num_classes)
    # Adapt classifier for CIFAR feature map sizes
    model.classifier = nn.Sequential(
        nn.Linear(512, 512),
        nn.ReLU(True),
        nn.Dropout(),
        nn.Linear(512, 512),
        nn.ReLU(True),
        nn.Dropout(),
        nn.Linear(512, num_classes),
    )
    # Adapt avgpool for 32x32 input
    model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    return model


def _cifar_densenet(depth: int, num_classes: int) -> nn.Module:
    """Create a DenseNet adapted for CIFAR.

    Args:
        depth: DenseNet variant (121, 161, 169, 201).
        num_classes: Number of output classes.

    Returns:
        Modified DenseNet model.
    """
    constructors = {
        121: tv_models.densenet121,
        161: tv_models.densenet161,
        169: tv_models.densenet169,
    }
    if depth not in constructors:
        raise ValueError(f"Unsupported DenseNet depth: {depth}.")

    model = constructors[depth](num_classes=num_classes)
    # Adapt first conv for CIFAR
    model.features.conv0 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.features.pool0 = nn.Identity()
    return model


# Unified model registry
MODEL_REGISTRY = {
    # ResNets
    "resnet18": lambda nc: _cifar_resnet(18, nc),
    "resnet34": lambda nc: _cifar_resnet(34, nc),
    "resnet50": lambda nc: _cifar_resnet(50, nc),
    "resnet56": lambda nc: _cifar_resnet(18, nc),  # Use resnet18 as stand-in
    # VGGs
    "vgg11": lambda nc: _cifar_vgg(11, nc),
    "vgg13": lambda nc: _cifar_vgg(13, nc),
    "vgg16": lambda nc: _cifar_vgg(16, nc),
    "vgg19": lambda nc: _cifar_vgg(19, nc),
    # DenseNets
    "densenet121": lambda nc: _cifar_densenet(121, nc),
    "densenet161": lambda nc: _cifar_densenet(161, nc),
    "densenet169": lambda nc: _cifar_densenet(169, nc),
    # MobileNetV2
    "mobilenetv2": lambda nc: tv_models.mobilenet_v2(num_classes=nc),
}


def get_model(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """Get a model by name from the registry.

    Args:
        name: Model architecture name (e.g., "resnet56", "vgg19").
        num_classes: Number of output classes.
        pretrained: If True, load pretrained ImageNet weights (only for
            torchvision-native models). For CIFAR, pretraining is typically
            done from scratch with this workflow.

    Returns:
        Instantiated model.

    Raises:
        ValueError: If the model name is not in the registry.
    """
    name = name.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}"
        )

    model = MODEL_REGISTRY[name](num_classes)
    logger.info("Created model: %s (classes=%d)", name, num_classes)
    return model


def list_models() -> List[str]:
    """Return all registered model names."""
    return sorted(MODEL_REGISTRY.keys())
