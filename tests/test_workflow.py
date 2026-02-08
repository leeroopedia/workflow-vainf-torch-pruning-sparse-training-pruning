"""Smoke tests for the sparse training pruning workflow components."""

import os
import sys
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.registry import get_model, list_models
from src.utils.config import load_config


class TestModelRegistry:
    def test_list_models_not_empty(self):
        models = list_models()
        assert len(models) > 0

    def test_get_resnet18(self):
        model = get_model("resnet18", num_classes=10)
        assert isinstance(model, nn.Module)
        # Verify output shape
        x = torch.randn(1, 3, 32, 32)
        out = model(x)
        assert out.shape == (1, 10)

    def test_get_vgg16(self):
        model = get_model("vgg16", num_classes=100)
        assert isinstance(model, nn.Module)
        x = torch.randn(1, 3, 32, 32)
        out = model(x)
        assert out.shape == (1, 100)

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            get_model("nonexistent_model", num_classes=10)


class TestConfig:
    def test_load_default_config(self):
        config_path = os.path.join(
            os.path.dirname(__file__), "..", "config", "default.yaml"
        )
        if os.path.exists(config_path):
            cfg = load_config(config_path)
            assert "dataset" in cfg
            assert "model" in cfg
            assert "method" in cfg

    def test_missing_config_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("nonexistent_config.yaml")
