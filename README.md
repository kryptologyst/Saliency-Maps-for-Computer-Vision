# Saliency Maps for Computer Vision

A comprehensive implementation of saliency map methods for computer vision interpretability, featuring multiple explanation techniques, evaluation metrics, and an interactive demo.

## ⚠️ DISCLAIMER

**This tool is for research and educational purposes only. Saliency maps may be unstable or misleading and should not be used for regulated decisions without human review.**

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Saliency-Maps-for-Computer-Vision.git
cd Saliency-Maps-for-Computer-Vision

# Install dependencies
pip install -r requirements.txt

# Or install in development mode
pip install -e .
```

### Basic Usage

```python
from src.models.wrapper import load_model
from src.explainers.saliency import SaliencyExplainer
from src.data.dataset import get_default_transform
import torch

# Load model
model = load_model("resnet50", pretrained=True)

# Load explainer
explainer = SaliencyExplainer(model)

# Load and preprocess image
transform = get_default_transform()
image = transform(your_image).unsqueeze(0)

# Generate saliency map
saliency_map = explainer.explain(image, method="grad_cam")
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/app.py
```

## Features

### Saliency Methods

- **Vanilla Gradients**: Basic gradient-based saliency
- **Grad-CAM**: Gradient-weighted Class Activation Mapping
- **Integrated Gradients**: Path-integrated gradients with baseline comparison
- **SmoothGrad**: Noise-averaged gradients for stability
- **Guided Backpropagation**: Guided backpropagation for sharper visualizations

### Evaluation Metrics

- **Faithfulness**: Deletion and insertion curves with AUC scores
- **Stability**: Correlation analysis across multiple runs
- **Sanity Checks**: Randomization tests to verify explanation quality

### Supported Models

- ResNet (50, 101, 152)
- VGG (16, 19)
- DenseNet (121, 161, 201)
- EfficientNet (B0-B7)

## Project Structure

```
saliency-maps-xai/
├── src/
│   ├── data/           # Data loading and preprocessing
│   ├── models/         # Model wrappers and utilities
│   ├── explainers/     # Saliency map implementations
│   ├── eval/           # Evaluation metrics and frameworks
│   ├── viz/            # Visualization utilities
│   └── utils/          # Device management and utilities
├── configs/            # Configuration files
├── scripts/            # Evaluation and training scripts
├── demo/               # Streamlit demo application
├── tests/              # Unit tests
├── data/               # Sample datasets
└── assets/             # Generated visualizations and results
```

## 🔧 Configuration

The project uses YAML configuration files. See `configs/config.yaml` for available options:

```yaml
model:
  name: "resnet50"
  pretrained: true
  num_classes: 1000

saliency_methods:
  vanilla_gradients:
    enabled: true
  grad_cam:
    enabled: true
    target_layers: ["layer4"]

evaluation:
  faithfulness:
    deletion_curve: true
    insertion_curve: true
    n_points: 20
```

## Evaluation

### Run Comprehensive Evaluation

```bash
python scripts/evaluate.py --config configs/config.yaml --n_samples 100
```

### Evaluation Metrics

- **Deletion AUC**: Higher is better (measures faithfulness)
- **Insertion AUC**: Higher is better (measures faithfulness)
- **Randomization Correlation**: Lower is better (measures sanity)

### Example Results

| Method | Deletion AUC | Insertion AUC | Randomization Corr |
|--------|-------------|---------------|-------------------|
| Grad-CAM | 0.742 | 0.891 | 0.023 |
| Integrated Gradients | 0.698 | 0.856 | 0.015 |
| SmoothGrad | 0.721 | 0.873 | 0.018 |

## Visualization

### Individual Saliency Maps

```python
from src.viz.plots import plot_saliency_map

plot_saliency_map(
    image_tensor,
    saliency_map,
    title="Grad-CAM Saliency Map",
    colormap="jet",
    alpha=0.6
)
```

### Method Comparison

```python
from src.viz.plots import plot_comparison

plot_comparison(
    image_tensor,
    [saliency_map1, saliency_map2],
    ["Grad-CAM", "Integrated Gradients"],
    title="Method Comparison"
)
```

## Testing

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src/

# Run specific test
pytest tests/test_saliency.py
```

## API Reference

### SaliencyExplainer

Main class for generating saliency maps.

```python
explainer = SaliencyExplainer(model, device)

# Generate saliency map
saliency_map = explainer.explain(
    inputs,
    method="grad_cam",
    target=target_class
)

# Generate for batch
saliency_maps = explainer.explain_batch(
    inputs,
    method="integrated_gradients",
    targets=target_classes
)
```

### SaliencyEvaluator

Comprehensive evaluation of saliency methods.

```python
evaluator = SaliencyEvaluator(model, device)

# Evaluate method
results = evaluator.evaluate_method(
    inputs,
    saliency_maps,
    targets
)

# Individual metrics
deletion_percentages, deletion_accuracies = evaluator.deletion_curve(
    inputs, saliency_maps, targets
)
```

## Research Applications

This project supports various research applications:

- **Model Interpretability**: Understanding what CNNs focus on
- **Bias Detection**: Identifying potential biases in model decisions
- **Model Debugging**: Finding failure modes and edge cases
- **Adversarial Robustness**: Analyzing model sensitivity to perturbations
- **Transfer Learning**: Understanding feature transferability

## 🛠️ Development

### Code Quality

```bash
# Format code
black src/ tests/

# Lint code
ruff src/ tests/

# Type checking
mypy src/
```

### Adding New Methods

1. Implement the method in `src/explainers/saliency.py`
2. Add configuration options in `configs/config.yaml`
3. Update the demo in `demo/app.py`
4. Add tests in `tests/test_saliency.py`

## Method Details

### Grad-CAM

Gradient-weighted Class Activation Mapping highlights important regions by combining gradient information with feature maps.

**Advantages**: Class-discriminative, no need for architectural changes
**Limitations**: Low resolution, only shows positive attributions

### Integrated Gradients

Computes gradients along the path from a baseline to the input, providing more stable attributions.

**Advantages**: Satisfies sensitivity and implementation invariance axioms
**Limitations**: Requires baseline selection, computationally expensive

### SmoothGrad

Averages gradients over multiple noisy versions of the input to reduce noise and improve visualization quality.

**Advantages**: Reduces noise, more stable visualizations
**Limitations**: Computationally expensive, may blur important details

## Limitations and Considerations

1. **Instability**: Saliency maps can vary significantly with small input changes
2. **Baseline Sensitivity**: Some methods are sensitive to baseline choice
3. **Resolution**: Grad-CAM produces low-resolution explanations
4. **Computational Cost**: Some methods require multiple forward/backward passes
5. **Model Dependency**: Explanations depend on the specific model architecture

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Captum team for the attribution library
- PyTorch team for the deep learning framework
- Streamlit team for the demo framework
- The broader XAI research community

## Support

For questions, issues, or contributions, please:
1. Check existing issues
2. Create a new issue with detailed description
3. Contact the maintainers

---

**Remember**: This tool is for research and educational purposes only. Always validate explanations with domain experts before making important decisions.
# Saliency-Maps-for-Computer-Vision
