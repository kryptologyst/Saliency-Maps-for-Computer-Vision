"""Saliency Maps XAI Package."""

__version__ = "1.0.0"
__author__ = "XAI Research Team"
__email__ = "xai@example.com"

from .explainers.saliency import SaliencyExplainer
from .models.wrapper import ModelWrapper, load_model
from .eval.metrics import SaliencyEvaluator
from .viz.plots import (
    plot_saliency_map,
    plot_comparison,
    plot_evaluation_curves,
    plot_leaderboard,
)
from .utils.device import get_device, set_seed
from .data.dataset import ImageDataset, get_default_transform

__all__ = [
    "SaliencyExplainer",
    "ModelWrapper",
    "load_model",
    "SaliencyEvaluator",
    "plot_saliency_map",
    "plot_comparison",
    "plot_evaluation_curves",
    "plot_leaderboard",
    "get_device",
    "set_seed",
    "ImageDataset",
    "get_default_transform",
]
