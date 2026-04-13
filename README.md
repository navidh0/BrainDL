# Image Classification using ResNet50V2

**A Complete Deep Learning Pipeline for 4-Class Image Classification with Explainability**

![Status](https://img.shields.io/badge/status-Active-brightgreen.svg)
![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Dataset Description](#dataset-description)
3. [Model Architecture](#model-architecture)
4. [Methodology](#methodology)
5. [Installation & Setup](#installation--setup)
6. [Training the Model](#training-the-model)
7. [Running the Application](#running-the-application)
8. [Results & Performance](#results--performance)
9. [Understanding Model Predictions](#understanding-model-predictions)
10. [Project Structure](#project-structure)
11. [References](#references)

---

## 🎯 Overview

This project demonstrates a complete deep learning pipeline for **4-class image classification** using transfer learning with ResNet50V2. The model is trained on a dataset with four distinct classes and includes explainability features via Grad-CAM visualization.

### Key Features

✅ **ResNet50V2 Transfer Learning** - Leverages pre-trained ImageNet weights  
✅ **Two-Stage Training Strategy** - Optimized fine-tuning for convergence  
✅ **Class Weighting** - Handles class imbalance automatically  
✅ **Data Augmentation** - Improves robustness with diverse transformations  
✅ **Grad-CAM Explainability** - Visualize model decision regions  
✅ **Comprehensive Evaluation** - Confusion matrix and per-class metrics  
✅ **Interactive Web Application** - Streamlit-based UI for inference  
✅ **GPU Acceleration** - Optimized for NVIDIA GPUs with mixed precision training  

---

## 📊 Dataset Description

### Structure

```
dataset/
├── Training/          # Training and validation split (80/20)
│   ├── glioma/        # 1140 samples
│   ├── meningioma/    # 1125 samples
│   ├── notumor/       # 1100 samples
│   └── pituitary/     # 1115 samples
└── Testing/           # Hold-out test set
    ├── glioma/        # 400 samples
    ├── meningioma/    # 400 samples
    ├── notumor/       # 400 samples
    └── pituitary/     # 400 samples
```

### Dataset Statistics

| Split | Samples | Per Class |
| ----- | ------- | --------- |
| **Training** | 4,480 | ~1,120 avg (near-balanced) |
| **Validation** | ~1,120 | ~280 avg (auto 20% split) |
| **Test** | 1,600 | 400 exactly |
| **Total** | 7,200 | — |

### Image Characteristics

- **Format**: JPG or PNG images
- **Size**: Resized to 224×224 pixels (ResNet50V2 standard)
- **Color Space**: RGB
- **Data Type**: uint8 (0-255)

### Data Pipeline

- Training data: 4,480 samples with automatic 80/20 validation split
- Test data: 1,600 samples held separately for final evaluation
- Dataset is near-balanced — class weights computed to 1.0 for all classes
- Batch processing with caching and prefetching for GPU efficiency

---

## 🏗️ Model Architecture

### Network Pipeline

```
Input (224×224×3)
    ↓
[Data Augmentation Layer]
    ├─ RandomFlip (horizontal & vertical)
    ├─ RandomRotation (±15°)
    ├─ RandomZoom (±15%)
    ├─ RandomContrast (±10%)
    └─ RandomBrightness (±10%)
    ↓
[Preprocessing: ResNet50V2 Normalization]
    ↓
[ResNet50V2 Base Model] (ImageNet pre-trained)
    └─ Last 20 layers unfrozen for fine-tuning
    ↓
[Classification Head]
    ├─ GlobalAveragePooling2D → 2048 dims
    ├─ BatchNormalization
    ├─ Dropout (0.5)
    └─ Dense (4 classes, softmax)
    ↓
Output (4 class probabilities)
```

### Architecture Details

| Component | Value | Purpose |
|-----------|-------|---------|
| **Base Model** | ResNet50V2 | Proven CNN architecture with strong feature extraction |
| **Input Shape** | 224×224×3 | Standard ResNet input size |
| **Dropout** | 0.5 | Prevents overfitting |
| **Pooling** | GlobalAveragePooling2D | Reduces spatial dimensions efficiently |
| **Fine-tune Layers** | Last 20 | Balances adaptation vs. preserving learned features |
| **Activation** | Softmax | Multi-class classification |
| **Loss** | SparseCategoricalCrossentropy | Efficient for integer class labels |

---

## 🔬 Methodology

### Two-Stage Training Strategy

#### Stage 1: Classification Head Training (3 epochs)

- **Base Model**: Frozen (ImageNet weights unchanged)
- **Training Focus**: Only the classification head layers
- **Learning Rate**: 1e-3 (aggressive)
- **Purpose**: Quickly adapt pre-trained features to the dataset
- **Benefit**: Stable convergence, prevents overfitting

#### Stage 2: Base Model Fine-tuning (20 epochs)

- **Base Model**: Last 20 layers unfrozen
- **Training Focus**: Both head and tunable base layers
- **Learning Rate**: 1e-4 with ReduceLROnPlateau callback
- **Purpose**: Adapt ResNet50V2 features for this specific dataset
- **Benefit**: Improved accuracy while maintaining ImageNet knowledge

### Training Components

#### Optimizer
- **Algorithm**: Adam
- **Stage 1 LR**: 1e-3 (constant)
- **Stage 2 LR**: 1e-4 (adjusted via ReduceLROnPlateau)

#### Callbacks

| Callback | Monitor | Action |
|----------|---------|--------|
| **EarlyStopping** | val_loss | Stop if no improvement for 5 epochs |
| **ReduceLROnPlateau** | val_loss | Reduce LR by 0.2× if plateau for 3 epochs |
| **ModelCheckpoint** | val_accuracy | Save best weights |
| **TensorBoard** | All metrics | Log to `./logs` |

#### Data Augmentation Strategy
- **RandomFlip**: Horizontal and vertical flipping
- **RandomRotation**: ±15 degrees
- **RandomZoom**: ±15% scaling
- **RandomContrast**: ±10% contrast adjustment
- **RandomBrightness**: ±10% brightness adjustment

#### Class Weighting
Automatically computed to handle class imbalance:
```
weight_i = total_samples / (num_classes × samples_in_class_i)
```

---

## 💾 Installation & Setup

### Prerequisites

- **Python**: 3.8 - 3.11
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended)
- **OS**: Windows, macOS, or Linux

### Step 1: Create Virtual Environment

```bash
# Using venv
python3 -m venv venv

# Activate
# On Linux/macOS:
source venv/bin/activate
# On Windows:
.\venv\Scripts\Activate.ps1
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Verify Setup

```bash
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__}'); print(f'GPUs: {len(tf.config.list_physical_devices(\"GPU\"))}')"
```

---

## 🚀 Training the Model

### Quick Start

```bash
# Activate environment
source venv/bin/activate

# Launch Jupyter Notebook
jupyter notebook train_resnet.ipynb
```

Execute all cells in order using `Kernel → Restart & Run All`.

### Expected Runtime

Actual measured on NVIDIA GPU (RTX-class) with 4,480 training samples:

| Stage | Epochs | Time (GPU) |
| ----- | ------ | ---------- |
| Stage 1 (head only) | 3 | ~52 sec |
| Stage 2 (fine-tuning) | up to 20 | ~3 min 14 sec |
| Evaluation + Grad-CAM | — | ~1 min 20 sec |
| **Total** | — | **~6 min** |

CPU training will be significantly slower (~10–20×).

### Monitor Training

#### TensorBoard
```bash
tensorboard --logdir ./logs
# Open http://localhost:6006
```

#### Training Logs
```bash
tail -f logs/training.log
```

### Output Files

After training completes, check the `./results/` directory:

- `training_history.png` - Accuracy and loss curves
- `confusion_matrix.png` - Per-class prediction matrix
- `classification_report.txt` - Precision, recall, F1 scores
- `gradcam_visualization.png` - Model attention visualizations

---

## 🎮 Running the Application

### Launch Web Interface

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

### Features

- **Image Upload**: JPG or PNG format
- **Real-time Prediction**: Confidence scores for all classes
- **Explainability**: Grad-CAM heatmap overlay
- **Confidence Distribution**: Per-class probability bars

### Usage

1. Click "📁 Upload an Image"
2. Select a JPG or PNG image
3. View results in three columns:
   - Left: Original image
   - Center: Prediction and confidence
   - Right: Grad-CAM visualization

---

## 📈 Results & Performance

### Training Curves

See `./results/training_history.png`

### Evaluation Metrics

Test set: 1,600 samples (400 per class) — **Test Loss: 0.3996 | Test Accuracy: 91.87%**

```
              precision    recall  f1-score   support

      glioma     0.9528    0.8075    0.8742       400
  meningioma     0.8735    0.8975    0.8853       400
     notumor     0.9343    0.9950    0.9637       400
   pituitary     0.9198    0.9750    0.9466       400

    accuracy                         0.9187      1600
   macro avg     0.9201    0.9188    0.9174      1600
weighted avg     0.9201    0.9187    0.9174      1600
```

| Class | Precision | Recall | F1-Score | Notes |
| ----- | --------- | ------ | -------- | ----- |
| **Glioma** | 0.953 | 0.808 | 0.874 | Lowest recall — model misses ~19% of glioma cases |
| **Meningioma** | 0.874 | 0.898 | 0.885 | Balanced performance |
| **No Tumor** | 0.934 | 0.995 | 0.964 | Best performing class |
| **Pituitary** | 0.920 | 0.975 | 0.947 | Strong recall |

**Key observation**: Glioma recall (80.8%) is the weak spot. The model is precise when it predicts glioma, but misses roughly 1 in 5 actual glioma cases. All other classes exceed 87% on both precision and recall.

**Interpretation**:
- **Precision**: Of predicted positives, how many are correct?
- **Recall**: Of actual positives, how many are detected?
- **F1**: Harmonic mean (balanced metric)

---

## 🎨 Understanding Model Predictions

### Grad-CAM Visualization

**Gradient-weighted Class Activation Mapping** shows which image regions influenced the model's prediction.

#### Color Guide

```
🔴 Red/Warm    → Strongest model attention
🟡 Yellow      → High attention
🟢 Green       → Moderate attention
🟦 Blue/Cool   → Low attention
```

#### Interpretation

- If important regions are highlighted → Model generalizes well
- If random noise is highlighted → Model may have learned artifacts
- Diffuse highlighting → Model uses broad features

#### Caveats

- Grad-CAM helps understand the model, not verify correctness
- Visual clarity doesn't guarantee correct predictions
- Use in conjunction with quantitative metrics

---

## 📁 Project Structure

```
.
├── train_resnet.ipynb          # Main training notebook
├── app.py                       # Streamlit web application
├── utils.py                     # Shared utility functions
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git configuration
├── README.md                    # This file
├── dataset/
│   ├── Training/
│   └── Testing/
├── results/                     # Output visualizations
├── logs/                        # Training logs and TensorBoard events
├── brain_tumor_resnet50v2.keras       # Best model weights
└── brain_tumor_resnet50v2_final.keras # Final model backup
```

---

## 📖 References

### ResNet Architecture
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) - He et al., CVPR 2015
- [Identity Mappings in Deep Residual Networks](https://arxiv.org/abs/1603.05027) - He et al., ECCV 2016

### Grad-CAM
- [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02055) - Selvaraju et al., ICCV 2016

### Transfer Learning
- [A Survey on Transfer Learning](https://ieeexplore.ieee.org/document/5288526) - Pan & Yang, IEEE TKDE 2010
- [Do Better ImageNet Models Transfer Better?](https://arxiv.org/abs/1805.08974) - Kornblith et al., CVPR 2019

### Data Augmentation
- [AutoAugment: Learning Augmentation Policies from Data](https://arxiv.org/abs/1805.09501) - Cubuk et al., ICML 2019
- [RandAugment: Practical automated data augmentation](https://arxiv.org/abs/1909.13719) - Cubuk et al., NeurIPS 2019

### Libraries
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras API Reference](https://keras.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 👤 Author

**Navid Hosseini** (2026)

---

## 📝 License

This project is provided under the MIT License for educational and research purposes.

---

## 🔗 Quick Links

- Training: `jupyter notebook train_resnet.ipynb`
- Inference: `streamlit run app.py`
- Logs: Check `logs/training.log`
- Metrics: Review `results/classification_report.txt`
