"""Evaluation metrics for saliency map methods."""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import roc_auc_score


class SaliencyEvaluator:
    """Evaluator for saliency map methods."""
    
    def __init__(self, model: nn.Module, device: Optional[torch.device] = None) -> None:
        """
        Initialize the evaluator.
        
        Args:
            model: The model to evaluate.
            device: Device to run computations on.
        """
        self.model = model
        self.device = device or next(model.parameters()).device
        self.model.eval()
    
    def deletion_curve(
        self,
        inputs: torch.Tensor,
        saliency_maps: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        n_points: int = 20,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute deletion curve for faithfulness evaluation.
        
        Args:
            inputs: Input tensors.
            saliency_maps: Saliency maps.
            targets: Target class indices.
            n_points: Number of points on the curve.
            
        Returns:
            Tuple of (percentages, accuracies).
        """
        if targets is None:
            with torch.no_grad():
                outputs = self.model(inputs)
                targets = outputs.argmax(dim=1)
        
        batch_size = inputs.size(0)
        percentages = np.linspace(0, 1, n_points)
        accuracies = []
        
        for p in percentages:
            # Create masked inputs by removing most important pixels
            masked_inputs = inputs.clone()
            
            for i in range(batch_size):
                saliency_map = saliency_maps[i]
                threshold = torch.quantile(saliency_map.flatten(), 1 - p)
                mask = saliency_map < threshold
                
                # Apply mask (set masked pixels to mean)
                masked_inputs[i] = torch.where(
                    mask.unsqueeze(0).expand_as(inputs[i]),
                    inputs[i].mean(dim=(1, 2), keepdim=True).expand_as(inputs[i]),
                    inputs[i]
                )
            
            # Compute accuracy on masked inputs
            with torch.no_grad():
                outputs = self.model(masked_inputs)
                predictions = outputs.argmax(dim=1)
                accuracy = (predictions == targets).float().mean().item()
                accuracies.append(accuracy)
        
        return percentages, np.array(accuracies)
    
    def insertion_curve(
        self,
        inputs: torch.Tensor,
        saliency_maps: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        n_points: int = 20,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute insertion curve for faithfulness evaluation.
        
        Args:
            inputs: Input tensors.
            saliency_maps: Saliency maps.
            targets: Target class indices.
            n_points: Number of points on the curve.
            
        Returns:
            Tuple of (percentages, accuracies).
        """
        if targets is None:
            with torch.no_grad():
                outputs = self.model(inputs)
                targets = outputs.argmax(dim=1)
        
        batch_size = inputs.size(0)
        percentages = np.linspace(0, 1, n_points)
        accuracies = []
        
        # Start with blank images (mean values)
        mean_values = inputs.mean(dim=(2, 3), keepdim=True).expand_as(inputs)
        
        for p in percentages:
            # Create inputs by adding most important pixels
            partial_inputs = mean_values.clone()
            
            for i in range(batch_size):
                saliency_map = saliency_maps[i]
                threshold = torch.quantile(saliency_map.flatten(), 1 - p)
                mask = saliency_map >= threshold
                
                # Add important pixels
                partial_inputs[i] = torch.where(
                    mask.unsqueeze(0).expand_as(inputs[i]),
                    inputs[i],
                    partial_inputs[i]
                )
            
            # Compute accuracy on partial inputs
            with torch.no_grad():
                outputs = self.model(partial_inputs)
                predictions = outputs.argmax(dim=1)
                accuracy = (predictions == targets).float().mean().item()
                accuracies.append(accuracy)
        
        return percentages, np.array(accuracies)
    
    def auc_score(
        self,
        percentages: np.ndarray,
        accuracies: np.ndarray,
    ) -> float:
        """
        Compute AUC score for deletion/insertion curves.
        
        Args:
            percentages: Percentage values.
            accuracies: Accuracy values.
            
        Returns:
            AUC score.
        """
        # For deletion curve, higher AUC is better
        # For insertion curve, higher AUC is better
        return np.trapz(accuracies, percentages)
    
    def stability_score(
        self,
        saliency_maps1: torch.Tensor,
        saliency_maps2: torch.Tensor,
        method: str = "spearman",
    ) -> float:
        """
        Compute stability score between two sets of saliency maps.
        
        Args:
            saliency_maps1: First set of saliency maps.
            saliency_maps2: Second set of saliency maps.
            method: Correlation method ('spearman' or 'kendall').
            
        Returns:
            Stability score.
        """
        batch_size = saliency_maps1.size(0)
        correlations = []
        
        for i in range(batch_size):
            map1 = saliency_maps1[i].flatten().cpu().numpy()
            map2 = saliency_maps2[i].flatten().cpu().numpy()
            
            if method == "spearman":
                corr, _ = spearmanr(map1, map2)
            elif method == "kendall":
                corr, _ = kendalltau(map1, map2)
            else:
                raise ValueError(f"Method {method} not supported")
            
            correlations.append(corr)
        
        return np.mean(correlations)
    
    def sanity_check_randomization(
        self,
        inputs: torch.Tensor,
        saliency_maps: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Perform sanity check by randomizing model parameters.
        
        Args:
            inputs: Input tensors.
            saliency_maps: Original saliency maps.
            targets: Target class indices.
            
        Returns:
            Dictionary with sanity check results.
        """
        if targets is None:
            with torch.no_grad():
                outputs = self.model(inputs)
                targets = outputs.argmax(dim=1)
        
        # Store original parameters
        original_params = {}
        for name, param in self.model.named_parameters():
            original_params[name] = param.data.clone()
        
        # Randomize parameters
        for param in self.model.parameters():
            param.data = torch.randn_like(param.data)
        
        # Generate saliency maps with randomized model
        randomized_saliency_maps = []
        for i in range(inputs.size(0)):
            single_input = inputs[i:i+1]
            target = targets[i]
            
            # Simple gradient-based saliency
            single_input.requires_grad_(True)
            outputs = self.model(single_input)
            target_output = outputs[0, target]
            
            gradients = torch.autograd.grad(
                target_output,
                single_input,
                create_graph=False,
                retain_graph=False,
            )[0]
            
            saliency = torch.abs(gradients).max(dim=1)[0]
            randomized_saliency_maps.append(saliency)
        
        randomized_saliency_maps = torch.cat(randomized_saliency_maps, dim=0)
        
        # Compute correlation
        stability_score = self.stability_score(saliency_maps, randomized_saliency_maps)
        
        # Restore original parameters
        for name, param in self.model.named_parameters():
            param.data = original_params[name]
        
        return {
            "randomization_correlation": stability_score,
            "is_sane": stability_score < 0.1,  # Low correlation indicates sanity
        }
    
    def evaluate_method(
        self,
        inputs: torch.Tensor,
        saliency_maps: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        n_points: int = 20,
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of a saliency method.
        
        Args:
            inputs: Input tensors.
            saliency_maps: Saliency maps.
            targets: Target class indices.
            n_points: Number of points for curves.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        if targets is None:
            with torch.no_grad():
                outputs = self.model(inputs)
                targets = outputs.argmax(dim=1)
        
        # Faithfulness evaluation
        deletion_percentages, deletion_accuracies = self.deletion_curve(
            inputs, saliency_maps, targets, n_points
        )
        insertion_percentages, insertion_accuracies = self.insertion_curve(
            inputs, saliency_maps, targets, n_points
        )
        
        deletion_auc = self.auc_score(deletion_percentages, deletion_accuracies)
        insertion_auc = self.auc_score(insertion_percentages, insertion_accuracies)
        
        # Sanity check
        sanity_results = self.sanity_check_randomization(inputs, saliency_maps, targets)
        
        return {
            "deletion_auc": deletion_auc,
            "insertion_auc": insertion_auc,
            "randomization_correlation": sanity_results["randomization_correlation"],
            "is_sane": sanity_results["is_sane"],
        }
