"""Streamlit demo for saliency map visualization."""

import os
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image

from src.data.dataset import get_default_transform
from src.explainers.saliency import SaliencyExplainer
from src.models.wrapper import load_model
from src.utils.device import get_device, set_seed
from src.viz.plots import plot_saliency_map, plot_comparison


def load_model_and_explainer(model_name: str = "resnet50") -> Tuple[torch.nn.Module, SaliencyExplainer]:
    """Load model and explainer."""
    device = get_device("auto")
    model = load_model(model_name, pretrained=True, device=device)
    explainer = SaliencyExplainer(model, device)
    return model, explainer


def preprocess_image(image: Image.Image, size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
    """Preprocess image for model input."""
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Add batch dimension
    tensor = transform(image).unsqueeze(0)
    return tensor


def get_model_predictions(model: torch.nn.Module, image_tensor: torch.Tensor) -> Tuple[int, float]:
    """Get model predictions."""
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = outputs.argmax(dim=1).item()
        confidence = probabilities[0, predicted_class].item()
    
    return predicted_class, confidence


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Saliency Maps XAI Demo",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Title and description
    st.title("🔍 Saliency Maps for Computer Vision")
    st.markdown("""
    This demo showcases various saliency map methods for explaining computer vision models.
    Upload an image and explore different explanation methods to understand what the model focuses on.
    """)
    
    # Disclaimer
    st.warning("""
    **DISCLAIMER**: This tool is for research and educational purposes only. 
    Saliency maps may be unstable or misleading and should not be used for regulated decisions without human review.
    """)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Model selection
    model_name = st.sidebar.selectbox(
        "Model",
        ["resnet50", "resnet101", "vgg16", "vgg19", "densenet121"],
        index=0
    )
    
    # Saliency methods selection
    available_methods = [
        "vanilla_gradients",
        "grad_cam", 
        "integrated_gradients",
        "smoothgrad",
        "guided_backprop"
    ]
    
    selected_methods = st.sidebar.multiselect(
        "Saliency Methods",
        available_methods,
        default=["vanilla_gradients", "grad_cam"]
    )
    
    # Advanced options
    st.sidebar.header("Advanced Options")
    
    target_class = st.sidebar.number_input(
        "Target Class (leave 0 for auto)",
        min_value=0,
        max_value=999,
        value=0,
        help="Specify target class index, or leave 0 for automatic selection"
    )
    
    colormap = st.sidebar.selectbox(
        "Colormap",
        ["jet", "hot", "viridis", "plasma", "inferno"],
        index=0
    )
    
    alpha = st.sidebar.slider(
        "Overlay Transparency",
        min_value=0.1,
        max_value=1.0,
        value=0.6,
        step=0.1
    )
    
    # Image upload
    st.header("Upload Image")
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload an image to analyze with saliency maps"
    )
    
    # Load model and explainer
    if 'model' not in st.session_state or 'explainer' not in st.session_state:
        with st.spinner("Loading model..."):
            model, explainer = load_model_and_explainer(model_name)
            st.session_state.model = model
            st.session_state.explainer = explainer
    
    # Process uploaded image
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Original Image")
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Preprocess image
        image_tensor = preprocess_image(image)
        
        # Get model predictions
        with st.spinner("Getting model predictions..."):
            predicted_class, confidence = get_model_predictions(st.session_state.model, image_tensor)
        
        with col2:
            st.subheader("Model Prediction")
            st.metric("Predicted Class", predicted_class)
            st.metric("Confidence", f"{confidence:.3f}")
            
            if target_class == 0:
                actual_target = predicted_class
                st.info(f"Using predicted class {predicted_class} as target")
            else:
                actual_target = target_class
                st.info(f"Using specified target class {target_class}")
        
        # Generate saliency maps
        if selected_methods:
            st.header("Saliency Maps")
            
            with st.spinner("Generating saliency maps..."):
                saliency_maps = {}
                
                for method in selected_methods:
                    try:
                        saliency_map = st.session_state.explainer.explain(
                            image_tensor,
                            method=method,
                            target=actual_target if target_class > 0 else None
                        )
                        saliency_maps[method] = saliency_map
                    except Exception as e:
                        st.error(f"Error generating {method}: {str(e)}")
                        continue
            
            if saliency_maps:
                # Display individual saliency maps
                for method, saliency_map in saliency_maps.items():
                    st.subheader(f"{method.replace('_', ' ').title()}")
                    
                    # Create temporary file for saving
                    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                        plot_saliency_map(
                            image_tensor,
                            saliency_map,
                            title=f"{method.replace('_', ' ').title()} Saliency Map",
                            colormap=colormap,
                            alpha=alpha,
                            save_path=tmp_file.name
                        )
                        
                        # Display the plot
                        st.image(tmp_file.name, use_column_width=True)
                        
                        # Clean up
                        os.unlink(tmp_file.name)
                
                # Comparison plot
                if len(saliency_maps) > 1:
                    st.subheader("Method Comparison")
                    
                    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                        plot_comparison(
                            image_tensor,
                            list(saliency_maps.values()),
                            list(saliency_maps.keys()),
                            title="Saliency Methods Comparison",
                            colormap=colormap,
                            alpha=alpha,
                            save_path=tmp_file.name
                        )
                        
                        st.image(tmp_file.name, use_column_width=True)
                        
                        # Clean up
                        os.unlink(tmp_file.name)
                
                # Download option
                st.subheader("Download Results")
                
                # Create a zip file with all results
                import zipfile
                import io
                
                zip_buffer = io.BytesIO()
                
                with zipfile.ZipFile(zip_buffer, 'w') as zip_file:
                    # Add original image
                    img_buffer = io.BytesIO()
                    image.save(img_buffer, format='PNG')
                    zip_file.writestr('original_image.png', img_buffer.getvalue())
                    
                    # Add saliency maps
                    for method, saliency_map in saliency_maps.items():
                        # Convert saliency map to image
                        saliency_np = saliency_map.detach().cpu().numpy()
                        if saliency_np.ndim == 3:
                            saliency_np = saliency_np[0]
                        
                        # Normalize to 0-255
                        saliency_np = (saliency_np - saliency_np.min()) / (saliency_np.max() - saliency_np.min() + 1e-8)
                        saliency_np = (saliency_np * 255).astype(np.uint8)
                        
                        # Convert to PIL Image
                        saliency_img = Image.fromarray(saliency_np, mode='L')
                        
                        # Save to zip
                        img_buffer = io.BytesIO()
                        saliency_img.save(img_buffer, format='PNG')
                        zip_file.writestr(f'{method}_saliency.png', img_buffer.getvalue())
                
                zip_buffer.seek(0)
                
                st.download_button(
                    label="Download All Results as ZIP",
                    data=zip_buffer.getvalue(),
                    file_name="saliency_results.zip",
                    mime="application/zip"
                )
        
        else:
            st.warning("Please select at least one saliency method.")
    
    else:
        st.info("Please upload an image to get started.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **About Saliency Maps:**
    - **Vanilla Gradients**: Basic gradient-based saliency
    - **Grad-CAM**: Gradient-weighted Class Activation Mapping
    - **Integrated Gradients**: Path-integrated gradients
    - **SmoothGrad**: Noise-averaged gradients
    - **Guided Backprop**: Guided backpropagation
    
    For more information, see the project documentation.
    """)


if __name__ == "__main__":
    main()
