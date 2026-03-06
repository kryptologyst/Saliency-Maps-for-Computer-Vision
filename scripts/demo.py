#!/usr/bin/env python3
"""Simple example script demonstrating saliency map generation."""

import torch
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

from src.models.wrapper import load_model
from src.explainers.saliency import SaliencyExplainer
from src.data.dataset import get_default_transform
from src.viz.plots import plot_saliency_map
from src.utils.device import get_device, set_seed


def main():
    """Main function demonstrating saliency map generation."""
    print("Saliency Maps XAI Demo")
    print("=" * 30)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Get device
    device = get_device("auto")
    print(f"Using device: {device}")
    
    # Load model
    print("Loading ResNet50 model...")
    model = load_model("resnet50", pretrained=True, device=device)
    
    # Create a sample image (red square)
    print("Creating sample image...")
    sample_image = Image.new('RGB', (224, 224), color='red')
    
    # Preprocess the image
    transform = get_default_transform()
    image_tensor = transform(sample_image).unsqueeze(0).to(device)
    
    # Get model predictions
    print("Getting model predictions...")
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = outputs.argmax(dim=1).item()
        confidence = probabilities[0, predicted_class].item()
    
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.3f}")
    
    # Initialize explainer
    print("Initializing saliency explainer...")
    explainer = SaliencyExplainer(model, device)
    
    # Generate saliency maps
    methods = ["vanilla_gradients", "integrated_gradients", "smoothgrad"]
    saliency_maps = {}
    
    for method in methods:
        print(f"Generating {method}...")
        try:
            saliency_map = explainer.explain(
                image_tensor,
                method=method,
                target=predicted_class
            )
            saliency_maps[method] = saliency_map
            print(f"✓ {method} completed")
        except Exception as e:
            print(f"✗ {method} failed: {e}")
    
    # Visualize results
    print(f"\nVisualizing {len(saliency_maps)} saliency maps...")
    
    for method, saliency_map in saliency_maps.items():
        print(f"Plotting {method}...")
        plot_saliency_map(
            image_tensor,
            saliency_map,
            title=f"{method.replace('_', ' ').title()} Saliency Map",
            colormap="jet",
            alpha=0.6
        )
    
    print("\nDemo completed successfully!")
    print("\nTo run the interactive demo, use:")
    print("streamlit run demo/app.py")
    
    print("\nTo run comprehensive evaluation, use:")
    print("python scripts/evaluate.py --n_samples 50")


if __name__ == "__main__":
    main()
