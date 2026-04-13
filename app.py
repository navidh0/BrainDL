"""
ResNet50V2 Image Classification Application

Interactive Streamlit web application for image classification using ResNet50V2.
Includes single image prediction with Grad-CAM explainability visualization.

Author: Navid Hosseini
Date: 2026
"""

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import sys
import logging

# Import utility functions
from utils import (
    make_gradcam_heatmap,
    display_gradcam,
)

# Logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Image Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Hide Streamlit footer and "Made with Streamlit"
hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# ============================================================================
# APP HEADER & DESCRIPTION
# ============================================================================

st.title("� Image Classification using ResNet50V2")

st.markdown("""
---
### Application Overview

This is a demonstration of image classification using ResNet50V2, a pre-trained deep learning model fine-tuned on a 4-class image dataset.

The model classifies images into 4 categories:

| Class | Label |
|-------|-------|
| **Class 0** | Glioma |
| **Class 1** | Meningioma |
| **Class 2** | No Tumor |
| **Class 3** | Pituitary |

### Model Details

- **Architecture**: ResNet50V2 (ImageNet pre-trained) with fine-tuned classification head
- **Training Method**: Two-stage transfer learning with class balancing
- **Input**: 224×224 RGB images
- **Output**: 4-class probability scores

### Visualization Features

The application includes **Grad-CAM (Gradient-weighted Class Activation Mapping)**, 
a technique that highlights the image regions contributing most to the model's prediction. 
This provides insight into how the model makes its decisions.

---
""")

# ============================================================================
# MODEL LOADING
# ============================================================================

@st.cache_resource
def load_model_and_config():
    """Load trained model and configuration."""
    model_path = 'brain_tumor_resnet50v2.keras'
    
    if not os.path.exists(model_path):
        return None, None, None
    
    try:
        model = tf.keras.models.load_model(model_path)
        class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
        
        # Extract base model for Grad-CAM
        base_model = None
        for layer in model.layers:
            if 'resnet50v2' in layer.name.lower():
                base_model = layer
                break
        
        return model, class_names, base_model
    
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None, None, None


# Load model
model, class_names, base_model = load_model_and_config()

if model is None or class_names is None or base_model is None:
    st.error(
        """
        ❌ **Model file not found!**
        
        Please ensure the trained model exists at: `brain_tumor_resnet50v2.keras`
        
        To train the model, run:
        ```bash
        jupyter notebook train_resnet.ipynb
        ```
        Then execute all cells to train and save the model.
        """
    )
    st.stop()

st.success("✅ Model loaded successfully!")

# ============================================================================
# USER INPUT & PREDICTION
# ============================================================================

uploaded_file = st.file_uploader(
    "📁 Upload an Image (JPG/PNG)",
    type=["jpg", "png", "jpeg"],
    help="Select an image file to classify"
)

if uploaded_file is not None:
    # Parse and preprocess image
    try:
        user_img = Image.open(uploaded_file).convert('RGB')
        img_resized = user_img.resize((224, 224))
        img_array = tf.keras.utils.img_to_array(img_resized)
        img_array_batch = tf.expand_dims(img_array, axis=0)
    except Exception as e:
        st.error(f"❌ Error processing image: {e}")
        st.stop()
    
    # Display three-column layout
    st.markdown("---")
    col1, col2, col3 = st.columns(3, gap="large")
    
    # ========================================================================
    # COLUMN 1: ORIGINAL IMAGE
    # ========================================================================
    with col1:
        st.subheader("📸 Input Image")
        st.image(user_img, use_container_width=True, caption="Original image")
    
    # ========================================================================
    # COLUMN 2: PREDICTION RESULTS
    # ========================================================================
    with col2:
        st.subheader("🤖 Model Prediction")
        
        with st.spinner("Analyzing image..."):
            predictions = model.predict(img_array_batch, verbose=0)[0]
            predicted_idx = np.argmax(predictions)
            predicted_class = class_names[predicted_idx]
            confidence = predictions[predicted_idx] * 100
        
        # Display prediction
        st.metric(
            "Predicted Class",
            f"{predicted_class.upper()}",
            delta=None
        )
        
        st.metric(
            "Confidence",
            f"{confidence:.2f}%",
            delta=None
        )
        
        # Confidence breakdown
        st.markdown("#### Confidence Distribution")
        for i, (name, prob) in enumerate(zip(class_names, predictions)):
            col_a, col_b = st.columns([3, 1])
            with col_a:
                st.progress(float(prob), text=f"{name.capitalize()}")
            with col_b:
                st.write(f"{prob*100:.1f}%")
    
    # ========================================================================
    # COLUMN 3: GRAD-CAM EXPLAINABILITY
    # ========================================================================
    with col3:
        st.subheader("🎨 Explainability (Grad-CAM)")
        
        with st.spinner("Generating visualization..."):
            try:
                heatmap = make_gradcam_heatmap(
                    img_array=img_array_batch,
                    model=model,
                    base_model=base_model,
                    last_conv_layer_name="conv5_block3_out"
                )
                overlay = display_gradcam(
                    img_array=img_array,
                    heatmap=heatmap,
                    alpha=0.4
                )
                st.image(overlay, use_container_width=True, caption="Grad-CAM Heatmap")
            
            except Exception as e:
                st.warning(f"Could not generate heatmap: {e}")

# ============================================================================
# INFORMATION & DISCLAIMER
# ============================================================================

st.markdown("---")
st.info(
    """
    ### ℹ️ About Grad-CAM
    
    **Gradient-weighted Class Activation Mapping (Grad-CAM)** is a visualization technique 
    that explains CNN predictions by showing which image regions the model attends to most.
    
    - **Red/Warm colors**: High model attention
    - **Blue/Cool colors**: Low model attention
    
    This helps understand the model's decision-making process.
    """
)

st.warning(
    """
    ### ⚠️ Disclaimer
    
    This application is a **research and educational demonstration**. 
    For any real-world applications, always validate model performance on your specific use case.
    """
)

st.markdown("---")
st.markdown(
    """
    **Version**: 1.0 | **Model**: ResNet50V2 | **Author**: Navid Hosseini | 2026
    """
)
