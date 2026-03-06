"""Visualization utilities for saliency maps."""

from typing import List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Colormap


def plot_saliency_map(
    image: torch.Tensor,
    saliency_map: torch.Tensor,
    title: str = "Saliency Map",
    colormap: Union[str, Colormap] = "jet",
    alpha: float = 0.6,
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> None:
    """
    Plot saliency map overlaid on the original image.
    
    Args:
        image: Original image tensor.
        saliency_map: Saliency map tensor.
        title: Plot title.
        colormap: Colormap for saliency visualization.
        alpha: Transparency of saliency overlay.
        figsize: Figure size.
        save_path: Path to save the plot.
        dpi: DPI for saved figure.
    """
    # Convert tensors to numpy
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    if isinstance(saliency_map, torch.Tensor):
        saliency_map = saliency_map.detach().cpu().numpy()
    
    # Handle batch dimension
    if image.ndim == 4:
        image = image[0]
    if saliency_map.ndim == 3:
        saliency_map = saliency_map[0]
    
    # Normalize image to [0, 1]
    if image.max() > 1:
        image = image / 255.0
    
    # Normalize saliency map
    saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min() + 1e-8)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Original image
    axes[0].imshow(image.transpose(1, 2, 0))
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    
    # Saliency map
    im = axes[1].imshow(saliency_map, cmap=colormap)
    axes[1].set_title("Saliency Map")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1])
    
    # Overlay
    axes[2].imshow(image.transpose(1, 2, 0))
    axes[2].imshow(saliency_map, cmap=colormap, alpha=alpha)
    axes[2].set_title("Overlay")
    axes[2].axis("off")
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    
    plt.show()


def plot_comparison(
    image: torch.Tensor,
    saliency_maps: List[torch.Tensor],
    method_names: List[str],
    title: str = "Saliency Map Comparison",
    colormap: Union[str, Colormap] = "jet",
    alpha: float = 0.6,
    figsize: Tuple[int, int] = (15, 10),
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> None:
    """
    Plot comparison of multiple saliency methods.
    
    Args:
        image: Original image tensor.
        saliency_maps: List of saliency map tensors.
        method_names: List of method names.
        title: Plot title.
        colormap: Colormap for saliency visualization.
        alpha: Transparency of saliency overlay.
        figsize: Figure size.
        save_path: Path to save the plot.
        dpi: DPI for saved figure.
    """
    n_methods = len(saliency_maps)
    n_cols = min(4, n_methods + 1)  # +1 for original image
    n_rows = (n_methods + 1 + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    # Convert image to numpy
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    
    if image.ndim == 4:
        image = image[0]
    
    # Normalize image
    if image.max() > 1:
        image = image / 255.0
    
    # Plot original image
    axes[0, 0].imshow(image.transpose(1, 2, 0))
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis("off")
    
    # Plot saliency maps
    for i, (saliency_map, method_name) in enumerate(zip(saliency_maps, method_names)):
        row = (i + 1) // n_cols
        col = (i + 1) % n_cols
        
        if isinstance(saliency_map, torch.Tensor):
            saliency_map = saliency_map.detach().cpu().numpy()
        
        if saliency_map.ndim == 3:
            saliency_map = saliency_map[0]
        
        # Normalize saliency map
        saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min() + 1e-8)
        
        # Plot overlay
        axes[row, col].imshow(image.transpose(1, 2, 0))
        axes[row, col].imshow(saliency_map, cmap=colormap, alpha=alpha)
        axes[row, col].set_title(method_name)
        axes[row, col].axis("off")
    
    # Hide unused subplots
    for i in range(n_methods + 1, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].axis("off")
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    
    plt.show()


def plot_evaluation_curves(
    deletion_percentages: np.ndarray,
    deletion_accuracies: np.ndarray,
    insertion_percentages: np.ndarray,
    insertion_accuracies: np.ndarray,
    method_name: str = "Method",
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> None:
    """
    Plot deletion and insertion curves for evaluation.
    
    Args:
        deletion_percentages: Deletion curve percentages.
        deletion_accuracies: Deletion curve accuracies.
        insertion_percentages: Insertion curve percentages.
        insertion_accuracies: Insertion curve accuracies.
        method_name: Name of the method.
        figsize: Figure size.
        save_path: Path to save the plot.
        dpi: DPI for saved figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Deletion curve
    ax1.plot(deletion_percentages, deletion_accuracies, 'b-', linewidth=2, marker='o')
    ax1.set_xlabel('Fraction of Pixels Removed')
    ax1.set_ylabel('Accuracy')
    ax1.set_title(f'{method_name} - Deletion Curve')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Insertion curve
    ax2.plot(insertion_percentages, insertion_accuracies, 'r-', linewidth=2, marker='o')
    ax2.set_xlabel('Fraction of Pixels Added')
    ax2.set_ylabel('Accuracy')
    ax2.set_title(f'{method_name} - Insertion Curve')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    
    plt.show()


def plot_leaderboard(
    results: dict,
    metric: str = "deletion_auc",
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> None:
    """
    Plot leaderboard of saliency methods.
    
    Args:
        results: Dictionary with method results.
        metric: Metric to plot.
        figsize: Figure size.
        save_path: Path to save the plot.
        dpi: DPI for saved figure.
    """
    methods = list(results.keys())
    values = [results[method][metric] for method in methods]
    
    # Sort by metric value
    sorted_pairs = sorted(zip(methods, values), key=lambda x: x[1], reverse=True)
    methods, values = zip(*sorted_pairs)
    
    plt.figure(figsize=figsize)
    bars = plt.bar(range(len(methods)), values, color='skyblue', edgecolor='navy', alpha=0.7)
    
    plt.xlabel('Methods')
    plt.ylabel(metric.replace('_', ' ').title())
    plt.title(f'Saliency Methods Leaderboard - {metric.replace("_", " ").title()}')
    plt.xticks(range(len(methods)), methods, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    
    plt.show()


def create_attention_heatmap(
    attention_weights: torch.Tensor,
    tokens: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None,
    dpi: int = 300,
) -> None:
    """
    Create attention heatmap visualization.
    
    Args:
        attention_weights: Attention weight tensor.
        tokens: List of token strings.
        figsize: Figure size.
        save_path: Path to save the plot.
        dpi: DPI for saved figure.
    """
    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.detach().cpu().numpy()
    
    plt.figure(figsize=figsize)
    plt.imshow(attention_weights, cmap='Blues', aspect='auto')
    plt.colorbar()
    
    if tokens:
        plt.xticks(range(len(tokens)), tokens, rotation=45, ha='right')
        plt.yticks(range(len(tokens)), tokens)
    
    plt.xlabel('Key Tokens')
    plt.ylabel('Query Tokens')
    plt.title('Attention Weights Heatmap')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    
    plt.show()
