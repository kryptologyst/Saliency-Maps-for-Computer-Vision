"""Core saliency map methods implementation."""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from captum.attr import (
    GradientShap,
    GuidedBackprop,
    IntegratedGradients,
    Saliency,
    SmoothGrad,
)
from captum.attr._utils.attribution import Attribution
from captum.attr._utils.gradient import compute_gradients


class SaliencyExplainer:
    """Main class for generating saliency maps using various methods."""
    
    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
    ) -> None:
        """
        Initialize the saliency explainer.
        
        Args:
            model: The model to explain.
            device: Device to run computations on.
        """
        self.model = model
        self.device = device or next(model.parameters()).device
        self.model.eval()
        
        # Initialize attribution methods
        self._init_attribution_methods()
    
    def _init_attribution_methods(self) -> None:
        """Initialize Captum attribution methods."""
        self.saliency = Saliency(self.model)
        self.guided_backprop = GuidedBackprop(self.model)
        self.integrated_gradients = IntegratedGradients(self.model)
        self.gradient_shap = GradientShap(self.model)
        self.smoothgrad = SmoothGrad(self.model)
    
    def vanilla_gradients(
        self,
        inputs: torch.Tensor,
        target: Optional[Union[int, torch.Tensor]] = None,
        baseline: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate vanilla gradient saliency map.
        
        Args:
            inputs: Input tensor.
            target: Target class index.
            baseline: Baseline tensor for comparison.
            
        Returns:
            Saliency map tensor.
        """
        if target is None:
            with torch.no_grad():
                outputs = self.model(inputs)
                target = outputs.argmax(dim=1)
        
        if isinstance(target, int):
            target = torch.tensor([target], device=self.device)
        
        # Compute gradients
        inputs.requires_grad_(True)
        outputs = self.model(inputs)
        
        if outputs.dim() > 1:
            target_outputs = outputs.gather(1, target.unsqueeze(1))
        else:
            target_outputs = outputs
        
        gradients = torch.autograd.grad(
            target_outputs.sum(),
            inputs,
            create_graph=False,
            retain_graph=False,
        )[0]
        
        # Take absolute value and max across channels
        saliency = torch.abs(gradients)
        if saliency.dim() == 4:  # Batch dimension
            saliency = saliency.max(dim=1)[0]
        
        return saliency
    
    def grad_cam(
        self,
        inputs: torch.Tensor,
        target: Optional[Union[int, torch.Tensor]] = None,
        layer_name: str = "layer4",
    ) -> torch.Tensor:
        """
        Generate Grad-CAM saliency map.
        
        Args:
            inputs: Input tensor.
            target: Target class index.
            layer_name: Name of the target layer.
            
        Returns:
            Grad-CAM saliency map.
        """
        if target is None:
            with torch.no_grad():
                outputs = self.model(inputs)
                target = outputs.argmax(dim=1)
        
        if isinstance(target, int):
            target = torch.tensor([target], device=self.device)
        
        # Get the target layer
        if hasattr(self.model, 'feature_layers') and layer_name in self.model.feature_layers:
            target_layer = self.model.feature_layers[layer_name]
        else:
            raise ValueError(f"Layer {layer_name} not found in model")
        
        # Forward pass to get activations
        activations = []
        gradients = []
        
        def hook_fn(module, input, output):
            activations.append(output)
        
        def grad_hook_fn(module, grad_input, grad_output):
            gradients.append(grad_output[0])
        
        hook = target_layer.register_forward_hook(hook_fn)
        grad_hook = target_layer.register_backward_hook(grad_hook_fn)
        
        try:
            # Forward pass
            inputs.requires_grad_(True)
            outputs = self.model(inputs)
            
            if outputs.dim() > 1:
                target_outputs = outputs.gather(1, target.unsqueeze(1))
            else:
                target_outputs = outputs
            
            # Backward pass
            target_outputs.sum().backward()
            
            # Get activations and gradients
            A = activations[0]  # Shape: [batch, channels, height, width]
            G = gradients[0]   # Shape: [batch, channels, height, width]
            
            # Compute weights
            weights = G.mean(dim=(2, 3))  # Global average pooling
            
            # Generate Grad-CAM
            grad_cam = torch.zeros_like(A)
            for i in range(A.size(1)):  # For each channel
                grad_cam[:, i, :, :] = weights[:, i].unsqueeze(-1).unsqueeze(-1) * A[:, i, :, :]
            
            grad_cam = grad_cam.sum(dim=1)  # Sum across channels
            grad_cam = torch.relu(grad_cam)  # Apply ReLU
            
            # Normalize
            grad_cam = grad_cam / (grad_cam.max() + 1e-8)
            
            return grad_cam
            
        finally:
            hook.remove()
            grad_hook.remove()
    
    def integrated_gradients(
        self,
        inputs: torch.Tensor,
        target: Optional[Union[int, torch.Tensor]] = None,
        baseline: Optional[torch.Tensor] = None,
        steps: int = 50,
    ) -> torch.Tensor:
        """
        Generate Integrated Gradients saliency map.
        
        Args:
            inputs: Input tensor.
            target: Target class index.
            baseline: Baseline tensor.
            steps: Number of integration steps.
            
        Returns:
            Integrated Gradients saliency map.
        """
        if baseline is None:
            baseline = torch.zeros_like(inputs)
        
        if target is None:
            with torch.no_grad():
                outputs = self.model(inputs)
                target = outputs.argmax(dim=1)
        
        if isinstance(target, int):
            target = torch.tensor([target], device=self.device)
        
        return self.integrated_gradients.attribute(
            inputs,
            target=target,
            baselines=baseline,
            n_steps=steps,
        )
    
    def smoothgrad(
        self,
        inputs: torch.Tensor,
        target: Optional[Union[int, torch.Tensor]] = None,
        n_samples: int = 25,
        noise_level: float = 0.1,
    ) -> torch.Tensor:
        """
        Generate SmoothGrad saliency map.
        
        Args:
            inputs: Input tensor.
            target: Target class index.
            n_samples: Number of noise samples.
            noise_level: Standard deviation of noise.
            
        Returns:
            SmoothGrad saliency map.
        """
        if target is None:
            with torch.no_grad():
                outputs = self.model(inputs)
                target = outputs.argmax(dim=1)
        
        if isinstance(target, int):
            target = torch.tensor([target], device=self.device)
        
        return self.smoothgrad.attribute(
            inputs,
            target=target,
            n_samples=n_samples,
            stdevs=noise_level,
        )
    
    def guided_backpropagation(
        self,
        inputs: torch.Tensor,
        target: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Generate Guided Backpropagation saliency map.
        
        Args:
            inputs: Input tensor.
            target: Target class index.
            
        Returns:
            Guided Backpropagation saliency map.
        """
        if target is None:
            with torch.no_grad():
                outputs = self.model(inputs)
                target = outputs.argmax(dim=1)
        
        if isinstance(target, int):
            target = torch.tensor([target], device=self.device)
        
        return self.guided_backprop.attribute(inputs, target=target)
    
    def explain(
        self,
        inputs: torch.Tensor,
        method: str = "vanilla_gradients",
        target: Optional[Union[int, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate saliency map using the specified method.
        
        Args:
            inputs: Input tensor.
            method: Saliency method to use.
            target: Target class index.
            **kwargs: Additional method-specific arguments.
            
        Returns:
            Saliency map tensor.
        """
        method_map = {
            "vanilla_gradients": self.vanilla_gradients,
            "grad_cam": self.grad_cam,
            "integrated_gradients": self.integrated_gradients,
            "smoothgrad": self.smoothgrad,
            "guided_backprop": self.guided_backpropagation,
        }
        
        if method not in method_map:
            raise ValueError(f"Method {method} not supported")
        
        return method_map[method](inputs, target, **kwargs)
    
    def explain_batch(
        self,
        inputs: torch.Tensor,
        method: str = "vanilla_gradients",
        targets: Optional[Union[List[int], torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate saliency maps for a batch of inputs.
        
        Args:
            inputs: Batch of input tensors.
            method: Saliency method to use.
            targets: Target class indices.
            **kwargs: Additional method-specific arguments.
            
        Returns:
            Batch of saliency map tensors.
        """
        batch_size = inputs.size(0)
        saliency_maps = []
        
        for i in range(batch_size):
            single_input = inputs[i:i+1]
            target = targets[i] if targets is not None else None
            
            saliency_map = self.explain(single_input, method, target, **kwargs)
            saliency_maps.append(saliency_map)
        
        return torch.cat(saliency_maps, dim=0)
