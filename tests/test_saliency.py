"""Tests for saliency map methods."""

import pytest
import torch
import torch.nn as nn

from src.explainers.saliency import SaliencyExplainer
from src.models.wrapper import ModelWrapper
from src.eval.metrics import SaliencyEvaluator
from src.utils.device import get_device, set_seed


class SimpleCNN(nn.Module):
    """Simple CNN for testing."""
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(64, num_classes)
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


@pytest.fixture
def simple_model():
    """Create a simple model for testing."""
    return SimpleCNN()


@pytest.fixture
def sample_input():
    """Create sample input tensor."""
    return torch.randn(1, 3, 32, 32)


@pytest.fixture
def sample_batch():
    """Create sample batch tensor."""
    return torch.randn(4, 3, 32, 32)


@pytest.fixture
def device():
    """Get device for testing."""
    return get_device("cpu")


def test_saliency_explainer_initialization(simple_model, device):
    """Test SaliencyExplainer initialization."""
    explainer = SaliencyExplainer(simple_model, device)
    assert explainer.model == simple_model
    assert explainer.device == device


def test_vanilla_gradients(simple_model, sample_input, device):
    """Test vanilla gradients method."""
    explainer = SaliencyExplainer(simple_model, device)
    
    saliency_map = explainer.vanilla_gradients(sample_input, target=0)
    
    assert isinstance(saliency_map, torch.Tensor)
    assert saliency_map.shape == (1, 32, 32)  # Single channel, same spatial dims
    assert saliency_map.min() >= 0  # Should be non-negative


def test_grad_cam(simple_model, sample_input, device):
    """Test Grad-CAM method."""
    explainer = SaliencyExplainer(simple_model, device)
    
    # Add feature_layers attribute for Grad-CAM
    simple_model.feature_layers = {"features": simple_model.features}
    
    saliency_map = explainer.grad_cam(sample_input, target=0, layer_name="features")
    
    assert isinstance(saliency_map, torch.Tensor)
    assert saliency_map.shape == (1, 1, 1)  # After adaptive pooling
    assert saliency_map.min() >= 0  # Should be non-negative


def test_integrated_gradients(simple_model, sample_input, device):
    """Test Integrated Gradients method."""
    explainer = SaliencyExplainer(simple_model, device)
    
    saliency_map = explainer.integrated_gradients(sample_input, target=0, steps=10)
    
    assert isinstance(saliency_map, torch.Tensor)
    assert saliency_map.shape == sample_input.shape


def test_smoothgrad(simple_model, sample_input, device):
    """Test SmoothGrad method."""
    explainer = SaliencyExplainer(simple_model, device)
    
    saliency_map = explainer.smoothgrad(sample_input, target=0, n_samples=5)
    
    assert isinstance(saliency_map, torch.Tensor)
    assert saliency_map.shape == sample_input.shape


def test_explain_method(simple_model, sample_input, device):
    """Test generic explain method."""
    explainer = SaliencyExplainer(simple_model, device)
    
    methods = ["vanilla_gradients", "integrated_gradients", "smoothgrad"]
    
    for method in methods:
        saliency_map = explainer.explain(sample_input, method=method, target=0)
        assert isinstance(saliency_map, torch.Tensor)


def test_explain_batch(simple_model, sample_batch, device):
    """Test batch explanation."""
    explainer = SaliencyExplainer(simple_model, device)
    
    saliency_maps = explainer.explain_batch(
        sample_batch,
        method="vanilla_gradients",
        targets=[0, 1, 2, 3]
    )
    
    assert isinstance(saliency_maps, torch.Tensor)
    assert saliency_maps.shape[0] == sample_batch.shape[0]


def test_saliency_evaluator_initialization(simple_model, device):
    """Test SaliencyEvaluator initialization."""
    evaluator = SaliencyEvaluator(simple_model, device)
    assert evaluator.model == simple_model
    assert evaluator.device == device


def test_deletion_curve(simple_model, sample_batch, device):
    """Test deletion curve computation."""
    evaluator = SaliencyEvaluator(simple_model, device)
    
    # Create dummy saliency maps
    saliency_maps = torch.rand(sample_batch.shape[0], sample_batch.shape[2], sample_batch.shape[3])
    targets = torch.tensor([0, 1, 2, 3])
    
    percentages, accuracies = evaluator.deletion_curve(
        sample_batch,
        saliency_maps,
        targets,
        n_points=5
    )
    
    assert len(percentages) == 5
    assert len(accuracies) == 5
    assert all(0 <= p <= 1 for p in percentages)
    assert all(0 <= a <= 1 for a in accuracies)


def test_insertion_curve(simple_model, sample_batch, device):
    """Test insertion curve computation."""
    evaluator = SaliencyEvaluator(simple_model, device)
    
    # Create dummy saliency maps
    saliency_maps = torch.rand(sample_batch.shape[0], sample_batch.shape[2], sample_batch.shape[3])
    targets = torch.tensor([0, 1, 2, 3])
    
    percentages, accuracies = evaluator.insertion_curve(
        sample_batch,
        saliency_maps,
        targets,
        n_points=5
    )
    
    assert len(percentages) == 5
    assert len(accuracies) == 5
    assert all(0 <= p <= 1 for p in percentages)
    assert all(0 <= a <= 1 for a in accuracies)


def test_stability_score(simple_model, device):
    """Test stability score computation."""
    evaluator = SaliencyEvaluator(simple_model, device)
    
    # Create dummy saliency maps
    saliency_maps1 = torch.rand(2, 32, 32)
    saliency_maps2 = torch.rand(2, 32, 32)
    
    score = evaluator.stability_score(saliency_maps1, saliency_maps2)
    
    assert isinstance(score, float)
    assert -1 <= score <= 1  # Correlation coefficient range


def test_auc_score(simple_model, device):
    """Test AUC score computation."""
    evaluator = SaliencyEvaluator(simple_model, device)
    
    percentages = torch.linspace(0, 1, 10).numpy()
    accuracies = torch.linspace(0.5, 1.0, 10).numpy()
    
    auc = evaluator.auc_score(percentages, accuracies)
    
    assert isinstance(auc, float)
    assert 0 <= auc <= 1


def test_sanity_check_randomization(simple_model, sample_batch, device):
    """Test sanity check with randomization."""
    evaluator = SaliencyEvaluator(simple_model, device)
    
    # Create dummy saliency maps
    saliency_maps = torch.rand(sample_batch.shape[0], sample_batch.shape[2], sample_batch.shape[3])
    targets = torch.tensor([0, 1, 2, 3])
    
    results = evaluator.sanity_check_randomization(sample_batch, saliency_maps, targets)
    
    assert "randomization_correlation" in results
    assert "is_sane" in results
    assert isinstance(results["randomization_correlation"], float)
    assert isinstance(results["is_sane"], bool)


def test_evaluate_method(simple_model, sample_batch, device):
    """Test comprehensive method evaluation."""
    evaluator = SaliencyEvaluator(simple_model, device)
    
    # Create dummy saliency maps
    saliency_maps = torch.rand(sample_batch.shape[0], sample_batch.shape[2], sample_batch.shape[3])
    targets = torch.tensor([0, 1, 2, 3])
    
    results = evaluator.evaluate_method(sample_batch, saliency_maps, targets)
    
    expected_keys = ["deletion_auc", "insertion_auc", "randomization_correlation", "is_sane"]
    for key in expected_keys:
        assert key in results
        assert isinstance(results[key], (float, bool))


def test_model_wrapper_initialization(device):
    """Test ModelWrapper initialization."""
    model = ModelWrapper("resnet50", pretrained=False, num_classes=10)
    
    assert isinstance(model.model, nn.Module)
    assert model.model_name == "resnet50"
    assert model.pretrained is False


def test_model_wrapper_forward(device):
    """Test ModelWrapper forward pass."""
    model = ModelWrapper("resnet50", pretrained=False, num_classes=10)
    model = model.to(device)
    
    sample_input = torch.randn(1, 3, 224, 224).to(device)
    output = model(sample_input)
    
    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, 10)


def test_device_utilities():
    """Test device utility functions."""
    device = get_device("cpu")
    assert device.type == "cpu"
    
    set_seed(42)
    # Test that seed is set (this is hard to verify directly, but should not raise errors)
    assert True


if __name__ == "__main__":
    pytest.main([__file__])
