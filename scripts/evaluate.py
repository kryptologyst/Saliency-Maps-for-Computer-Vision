"""Main evaluation script for saliency map methods."""

import argparse
import os
from pathlib import Path
from typing import Dict, List

import torch
import yaml
from omegaconf import OmegaConf
from tqdm import tqdm

from src.data.dataset import ImageDataset, create_sample_dataset, get_default_transform
from src.eval.metrics import SaliencyEvaluator
from src.explainers.saliency import SaliencyExplainer
from src.models.wrapper import load_model
from src.utils.device import get_device, set_seed
from src.viz.plots import plot_evaluation_curves, plot_leaderboard


def evaluate_saliency_methods(
    model_name: str = "resnet50",
    data_dir: str = "data",
    methods: List[str] = None,
    batch_size: int = 8,
    n_samples: int = 50,
    device: str = "auto",
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate multiple saliency methods.
    
    Args:
        model_name: Name of the model to use.
        data_dir: Directory containing test data.
        methods: List of saliency methods to evaluate.
        batch_size: Batch size for evaluation.
        n_samples: Number of samples to evaluate.
        device: Device to use.
        seed: Random seed.
        
    Returns:
        Dictionary with evaluation results.
    """
    if methods is None:
        methods = [
            "vanilla_gradients",
            "grad_cam",
            "integrated_gradients",
            "smoothgrad",
            "guided_backprop",
        ]
    
    # Set seed for reproducibility
    set_seed(seed)
    
    # Get device
    device = get_device(device)
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading {model_name} model...")
    model = load_model(model_name, pretrained=True, device=device)
    
    # Create sample dataset if data doesn't exist
    if not Path(data_dir).exists():
        print(f"Creating sample dataset in {data_dir}...")
        create_sample_dataset(data_dir)
    
    # Load dataset
    transform = get_default_transform()
    dataset = ImageDataset(data_dir, transform=transform)
    
    if len(dataset) == 0:
        raise ValueError(f"No images found in {data_dir}")
    
    # Create data loader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
    )
    
    # Initialize explainer and evaluator
    explainer = SaliencyExplainer(model, device)
    evaluator = SaliencyEvaluator(model, device)
    
    # Collect samples for evaluation
    print(f"Collecting {n_samples} samples for evaluation...")
    all_inputs = []
    all_targets = []
    
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        if len(all_inputs) * batch_size >= n_samples:
            break
        
        all_inputs.append(inputs.to(device))
        all_targets.append(targets.to(device))
    
    # Concatenate and limit to n_samples
    inputs = torch.cat(all_inputs, dim=0)[:n_samples]
    targets = torch.cat(all_targets, dim=0)[:n_samples]
    
    print(f"Evaluating {len(inputs)} samples...")
    
    # Evaluate each method
    results = {}
    
    for method in methods:
        print(f"\nEvaluating {method}...")
        
        try:
            # Generate saliency maps
            saliency_maps = explainer.explain_batch(
                inputs,
                method=method,
                targets=targets,
            )
            
            # Evaluate the method
            method_results = evaluator.evaluate_method(
                inputs,
                saliency_maps,
                targets,
            )
            
            results[method] = method_results
            print(f"{method} results: {method_results}")
            
        except Exception as e:
            print(f"Error evaluating {method}: {e}")
            results[method] = {
                "deletion_auc": 0.0,
                "insertion_auc": 0.0,
                "randomization_correlation": 1.0,
                "is_sane": False,
            }
    
    return results


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Evaluate saliency map methods")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--model", type=str, default="resnet50", help="Model name")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--methods", nargs="+", help="Saliency methods to evaluate")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--n_samples", type=int, default=50, help="Number of samples")
    parser.add_argument("--device", type=str, default="auto", help="Device to use")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    
    args = parser.parse_args()
    
    # Load config
    if os.path.exists(args.config):
        config = OmegaConf.load(args.config)
        print(f"Loaded config from {args.config}")
    else:
        config = OmegaConf.create({})
        print("Using default config")
    
    # Override with command line arguments
    if args.model != "resnet50":
        config.model.name = args.model
    if args.data_dir != "data":
        config.data_dir = args.data_dir
    if args.methods:
        config.saliency_methods = {method: {"enabled": True} for method in args.methods}
    if args.batch_size != 8:
        config.data.batch_size = args.batch_size
    if args.device != "auto":
        config.device = args.device
    if args.seed != 42:
        config.seed = args.seed
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Get enabled methods
    enabled_methods = []
    if hasattr(config, 'saliency_methods'):
        for method, method_config in config.saliency_methods.items():
            if method_config.get('enabled', True):
                enabled_methods.append(method)
    else:
        enabled_methods = [
            "vanilla_gradients",
            "grad_cam",
            "integrated_gradients",
            "smoothgrad",
            "guided_backprop",
        ]
    
    # Run evaluation
    results = evaluate_saliency_methods(
        model_name=config.get('model', {}).get('name', args.model),
        data_dir=config.get('data_dir', args.data_dir),
        methods=enabled_methods,
        batch_size=config.get('data', {}).get('batch_size', args.batch_size),
        n_samples=args.n_samples,
        device=config.get('device', args.device),
        seed=config.get('seed', args.seed),
    )
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    for method, method_results in results.items():
        print(f"\n{method.upper()}:")
        for metric, value in method_results.items():
            print(f"  {metric}: {value:.4f}")
    
    # Create leaderboard plots
    print("\nCreating leaderboard plots...")
    
    # Deletion AUC leaderboard
    plot_leaderboard(
        results,
        metric="deletion_auc",
        save_path=os.path.join(args.output_dir, "deletion_auc_leaderboard.png"),
    )
    
    # Insertion AUC leaderboard
    plot_leaderboard(
        results,
        metric="insertion_auc",
        save_path=os.path.join(args.output_dir, "insertion_auc_leaderboard.png"),
    )
    
    # Save results
    results_file = os.path.join(args.output_dir, "evaluation_results.yaml")
    with open(results_file, 'w') as f:
        yaml.dump(results, f, default_flow_style=False)
    
    print(f"\nResults saved to {results_file}")
    print(f"Plots saved to {args.output_dir}")


if __name__ == "__main__":
    main()
