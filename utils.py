"""
Utility functions for ResNet50V2 image classification.

This module provides reusable functions for data loading, model building,
training, evaluation, and visualization across both the Jupyter notebook
and Streamlit application.

Author: Navid Hosseini
Date: 2026
"""

import os
from typing import Tuple, Dict, Any, Optional
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, applications, callbacks
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import logging


# Configure logging with proper directory structure
os.makedirs('./logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('./logs/training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ============================================================================
# 1. DATASET LOADING UTILITIES
# ============================================================================

def load_datasets(
    train_dir: str,
    test_dir: str,
    img_height: int = 224,
    img_width: int = 224,
    batch_size: int = 32,
    validation_split: float = 0.2,
    seed: int = 42
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list]:
    """
    Load training, validation, and test datasets from directories.
    
    Args:
        train_dir: Path to training dataset directory
        test_dir: Path to test dataset directory
        img_height: Image height (default: 224 for ResNet)
        img_width: Image width (default: 224 for ResNet)
        batch_size: Batch size for data loading
        validation_split: Fraction of training data for validation
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_ds, val_ds, test_ds, class_names)
    """
    try:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=validation_split,
            subset="training",
            seed=seed,
            image_size=(img_height, img_width),
            batch_size=batch_size
        )

        val_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            validation_split=validation_split,
            subset="validation",
            seed=seed,
            image_size=(img_height, img_width),
            batch_size=batch_size
        )

        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            seed=seed,
            image_size=(img_height, img_width),
            batch_size=batch_size,
            shuffle=False
        )

        class_names = train_ds.class_names
        logger.info(f"✅ Datasets loaded successfully. Classes: {class_names}")
        return train_ds, val_ds, test_ds, class_names

    except FileNotFoundError as e:
        logger.error(f"❌ Dataset directories not found: {e}")
        raise


def optimize_datasets(
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    test_ds: tf.data.Dataset
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Apply caching and prefetching to datasets for performance optimization.
    
    Args:
        train_ds: Training dataset
        val_ds: Validation dataset
        test_ds: Test dataset
    
    Returns:
        Tuple of optimized (train_ds, val_ds, test_ds)
    """
    AUTOTUNE = tf.data.AUTOTUNE
    
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    logger.info("✅ Datasets optimized with caching and prefetching")
    return train_ds, val_ds, test_ds


def compute_class_weights(train_ds: tf.data.Dataset) -> Dict[int, float]:
    """
    Compute class weights to handle potential imbalance in dataset.
    
    Args:
        train_ds: Training dataset
    
    Returns:
        Dictionary mapping class index to weight
    """
    class_counts = {}
    for images, labels in train_ds:
        unique_labels = tf.unique(labels)[0]
        for label in unique_labels.numpy():
            class_counts[int(label)] = class_counts.get(int(label), 0) + len(labels)

    total_samples = sum(class_counts.values())
    num_classes = len(class_counts)
    
    class_weights = {
        i: total_samples / (num_classes * max(class_counts.get(i, 1), 1))
        for i in range(num_classes)
    }
    
    logger.info(f"📊 Class weights computed: {class_weights}")
    return class_weights


# ============================================================================
# 2. DATA AUGMENTATION UTILITIES
# ============================================================================

def create_data_augmentation(seed: int = 42) -> tf.keras.Sequential:
    """
    Create data augmentation pipeline for training.
    
    Applies: flip, rotation, zoom, contrast, brightness transformations.
    
    Args:
        seed: Random seed
    
    Returns:
        Keras Sequential model for augmentation
    """
    tf.random.set_seed(seed)
    
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.1),
        layers.RandomBrightness(0.1)
    ])
    
    logger.info("✅ Data augmentation pipeline created")
    return augmentation


# ============================================================================
# 3. MODEL BUILDING UTILITIES
# ============================================================================

def build_resnet50v2_model(
    img_height: int,
    img_width: int,
    num_classes: int,
    data_augmentation: tf.keras.Sequential,
    fine_tune_layers: int = 20
) -> tf.keras.Model:
    """
    Build ResNet50V2 transfer learning model with custom classification head.
    
    Architecture:
    - Base: ResNet50V2 (ImageNet pre-trained)
    - Fine-tune: Last N layers unfrozen
    - Head: GlobalAveragePooling2D → BatchNorm → Dropout → Dense(softmax)
    
    Args:
        img_height: Input image height
        img_width: Input image width
        num_classes: Number of output classes
        data_augmentation: Augmentation pipeline
        fine_tune_layers: Number of base model layers to unfreeze
    
    Returns:
        Compiled Keras model
    """
    preprocess_input = applications.resnet_v2.preprocess_input
    
    # Load base model
    base_model = applications.ResNet50V2(
        input_shape=(img_height, img_width, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze all layers initially
    base_model.trainable = False
    
    # Construct model
    inputs = tf.keras.Input(shape=(img_height, img_width, 3))
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs)
    
    logger.info(f"✅ Model built: ResNet50V2 transfer learning")
    logger.info(f"   - Input shape: ({img_height}, {img_width}, 3)")
    logger.info(f"   - Output classes: {num_classes}")
    logger.info(f"   - Fine-tune layers: {fine_tune_layers} of {len(base_model.layers)}")
    
    return model, base_model


# ============================================================================
# 4. TRAINING UTILITIES
# ============================================================================

def create_callbacks(
    model_save_path: str = 'brain_tumor_resnet50v2.keras',
    tensorboard_dir: str = './logs'
) -> list:
    """
    Create training callbacks for monitoring and optimization.
    
    Callbacks:
    - EarlyStopping: Stop if validation loss plateaus
    - ReduceLROnPlateau: Reduce learning rate if stuck
    - ModelCheckpoint: Save best model weights
    - TensorBoard: Real-time metrics visualization
    
    Args:
        model_save_path: Path to save best model
        tensorboard_dir: Directory for TensorBoard logs
    
    Returns:
        List of Keras callbacks
    """
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    checkpoint = callbacks.ModelCheckpoint(
        model_save_path,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    tensorboard = callbacks.TensorBoard(
        log_dir=tensorboard_dir,
        histogram_freq=1,
        write_graph=True,
        update_freq='epoch'
    )
    
    logger.info("✅ Training callbacks created")
    
    return [early_stopping, reduce_lr, checkpoint, tensorboard]


def do_stage1_training(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int = 3,
    learning_rate: float = 1e-3,
    class_weights: Optional[Dict[int, float]] = None
) -> tf.keras.callbacks.History:
    """
    Stage 1: Train only the classification head (base model frozen).
    
    Args:
        model: Keras model
        train_ds: Training dataset
        val_ds: Validation dataset
        epochs: Number of training epochs
        learning_rate: Learning rate for Adam optimizer
        class_weights: Class weights for imbalance handling
    
    Returns:
        Training history object
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy']
    )
    
    logger.info("\n" + "="*60)
    logger.info("STAGE 1: Training Classification Head (Base Frozen)")
    logger.info("="*60)
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        verbose=1
    )
    
    logger.info("✅ Stage 1 training completed")
    return history


def do_stage2_training(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int = 20,
    fine_tune_layers: int = 20,
    learning_rate: float = 1e-4,
    class_weights: Optional[Dict[int, float]] = None,
    callbacks_list: Optional[list] = None
) -> tf.keras.callbacks.History:
    """
    Stage 2: Fine-tune the base model (unfreeze last N layers).
    
    Args:
        model: Full Keras model
        base_model: Base ResNet50V2 model
        train_ds: Training dataset
        val_ds: Validation dataset
        epochs: Number of training epochs
        fine_tune_layers: Number of layers to unfreeze
        learning_rate: Learning rate for fine-tuning
        class_weights: Class weights for imbalance handling
        callbacks_list: List of callback objects
    
    Returns:
        Training history object
    """
    # Unfreeze base model layers
    base_model.trainable = True
    for layer in base_model.layers[:-fine_tune_layers]:
        layer.trainable = False
    
    # Use float learning rate (ReduceLROnPlateau callback will adjust it dynamically)
    # Note: Cannot use both a LearningRateSchedule AND ReduceLROnPlateau together
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
        metrics=['accuracy']
    )
    
    logger.info("\n" + "="*60)
    logger.info(f"STAGE 2: Fine-tuning Base Model (Last {fine_tune_layers} Layers)")
    logger.info("="*60)
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks_list,
        class_weight=class_weights,
        verbose=1
    )
    
    logger.info("✅ Stage 2 training completed")
    return history


# ============================================================================
# 5. EVALUATION UTILITIES
# ============================================================================

def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: list
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Evaluate model on test dataset and generate metrics.
    
    Args:
        model: Trained Keras model
        test_ds: Test dataset
        class_names: List of class names
    
    Returns:
        Tuple of (test_loss, test_accuracy, true_labels, predictions)
    """
    logger.info("\n" + "="*60)
    logger.info("EVALUATION ON TEST SET")
    logger.info("="*60)
    
    # Basic metrics
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    logger.info(f"Test Loss: {test_loss:.4f}")
    logger.info(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Extract true labels and predictions
    true_labels = tf.concat([y for x, y in test_ds], axis=0).numpy()
    predictions = model.predict(test_ds, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    
    return test_loss, test_accuracy, true_labels, predicted_labels


def plot_confusion_matrix(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    class_names: list,
    save_path: Optional[str] = None
) -> None:
    """
    Generate and display confusion matrix heatmap.
    
    Args:
        true_labels: Ground truth labels
        predicted_labels: Model predictions
        class_names: List of class names
        save_path: Optional path to save figure
    """
    cm_matrix = confusion_matrix(true_labels, predicted_labels)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_matrix,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Count'}
    )
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix - Test Dataset', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"📊 Confusion matrix saved: {save_path}")
    
    plt.show()


def print_classification_report(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    class_names: list,
    save_path: Optional[str] = None
) -> str:
    """
    Generate detailed classification report.
    
    Args:
        true_labels: Ground truth labels
        predicted_labels: Model predictions
        class_names: List of class names
        save_path: Optional path to save report
    
    Returns:
        Classification report string
    """
    report = classification_report(
        true_labels,
        predicted_labels,
        target_names=class_names,
        digits=4
    )
    
    logger.info("\n" + "="*60)
    logger.info("CLASSIFICATION REPORT")
    logger.info("="*60)
    logger.info(f"\n{report}")
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report)
        logger.info(f"📄 Report saved: {save_path}")
    
    return report


def plot_training_history(
    stage1_history: Optional[tf.keras.callbacks.History] = None,
    stage2_history: Optional[tf.keras.callbacks.History] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Plot training and validation metrics over epochs.
    
    Args:
        stage1_history: History from stage 1 training
        stage2_history: History from stage 2 training
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Combine histories
    all_histories = []
    labels = []
    if stage1_history is not None:
        all_histories.append(stage1_history)
        labels.append('Stage 1 (Head Training)')
    if stage2_history is not None:
        all_histories.append(stage2_history)
        labels.append('Stage 2 (Fine-tuning)')
    
    # Determine offset for stage 2
    stage1_epochs = len(stage1_history.history['loss']) if stage1_history else 0
    
    # Plot Accuracy
    ax = axes[0]
    if stage1_history:
        ax.plot(stage1_history.history['accuracy'], label=f'{labels[0]} - Train')
        ax.plot(stage1_history.history['val_accuracy'], label=f'{labels[0]} - Val', linestyle='--')
    if stage2_history:
        epochs_offset = stage1_epochs + np.arange(len(stage2_history.history['accuracy']))
        ax.plot(epochs_offset, stage2_history.history['accuracy'], label=f'{labels[-1]} - Train')
        ax.plot(epochs_offset, stage2_history.history['val_accuracy'], label=f'{labels[-1]} - Val', linestyle='--')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Accuracy', fontsize=11)
    ax.set_title('Model Accuracy', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Plot Loss
    ax = axes[1]
    if stage1_history:
        ax.plot(stage1_history.history['loss'], label=f'{labels[0]} - Train')
        ax.plot(stage1_history.history['val_loss'], label=f'{labels[0]} - Val', linestyle='--')
    if stage2_history:
        epochs_offset = stage1_epochs + np.arange(len(stage2_history.history['loss']))
        ax.plot(epochs_offset, stage2_history.history['loss'], label=f'{labels[-1]} - Train')
        ax.plot(epochs_offset, stage2_history.history['val_loss'], label=f'{labels[-1]} - Val', linestyle='--')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.set_title('Model Loss', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"📈 Training history plot saved: {save_path}")
    
    plt.show()


# ============================================================================
# 6. GRAD-CAM EXPLAINABILITY UTILITIES
# ============================================================================

def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    last_conv_layer_name: str = "conv5_block3_out",
    pred_index: Optional[int] = None
) -> np.ndarray:
    """
    Generate Grad-CAM heatmap for model explainability.
    
    Grad-CAM highlights regions of the input image that contribute most
    to the model's prediction.
    
    Args:
        img_array: Input image array (preprocessed, with batch dimension)
        model: Full Keras model
        base_model: Base ResNet50V2 model
        last_conv_layer_name: Name of last conv layer for activation
        pred_index: Class index for heatmap (None = predicted class)
    
    Returns:
        Heatmap array (normalized 0-1)
    """
    # Create sub-model for grad computation
    inner_model = tf.keras.models.Model(
        [base_model.inputs],
        [base_model.get_layer(last_conv_layer_name).output, base_model.output]
    )
    
    # Preprocess input
    preprocessed_input = tf.keras.applications.resnet_v2.preprocess_input(img_array)
    
    with tf.GradientTape() as tape:
        last_conv_layer_output, base_output = inner_model(preprocessed_input)
        
        # Pass through top layers
        preds = base_output
        resnet_idx = model.layers.index(base_model)
        for layer in model.layers[resnet_idx+1:]:
            preds = layer(preds)
        
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    # Compute gradients
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Generate heatmap
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    
    return heatmap.numpy()


def display_gradcam(
    img_array: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4
) -> 'PIL.Image.Image':
    """
    Overlay Grad-CAM heatmap on original image.
    
    Args:
        img_array: Original image array
        heatmap: Grad-CAM heatmap
        alpha: Transparency factor for heatmap overlay
    
    Returns:
        PIL Image with heatmap overlay
    """
    img = img_array[0] if len(img_array.shape) == 4 else img_array
    
    # Rescale heatmap to 0-255
    heatmap = np.uint8(255 * heatmap)
    
    # Colorize with jet colormap
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    
    # Resize and overlay
    jet_heatmap_img = tf.keras.utils.array_to_img(jet_heatmap)
    jet_heatmap_img = jet_heatmap_img.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.utils.img_to_array(jet_heatmap_img)
    
    # Superimpose
    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = tf.keras.utils.array_to_img(superimposed_img)
    
    return superimposed_img


def visualize_gradcam_samples(
    test_ds: tf.data.Dataset,
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    class_names: list,
    num_samples: int = 3,
    save_path: Optional[str] = None
) -> None:
    """
    Visualize Grad-CAM for multiple test samples.
    
    Args:
        test_ds: Test dataset
        model: Trained model
        base_model: Base ResNet model
        class_names: List of class names
        num_samples: Number of samples to visualize
        save_path: Optional path to save figure
    """
    plt.figure(figsize=(15, 5 * num_samples))
    
    for images, labels in test_ds.take(1):
        for i in range(min(num_samples, len(images))):
            img_array = tf.expand_dims(images[i], axis=0)
            
            # Get prediction
            preds = model.predict(img_array, verbose=0)
            pred_idx = np.argmax(preds[0])
            pred_label = class_names[pred_idx]
            true_label = class_names[labels[i]]
            confidence = preds[0][pred_idx] * 100
            
            # Generate Grad-CAM
            heatmap = make_gradcam_heatmap(img_array, model, base_model)
            overlay = display_gradcam(images[i].numpy(), heatmap)
            
            # Original image
            ax = plt.subplot(num_samples, 2, i * 2 + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)", fontsize=10)
            plt.axis("off")
            
            # Grad-CAM overlay
            ax = plt.subplot(num_samples, 2, i * 2 + 2)
            plt.imshow(overlay)
            plt.title("Grad-CAM Explainability", fontsize=10)
            plt.axis("off")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"🎨 Grad-CAM visualization saved: {save_path}")
    
    plt.show()


# ============================================================================
# 7. HELPER UTILITIES
# ============================================================================

def setup_gpu() -> None:
    """Configure GPU for optimal performance."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"GPU configured: {len(gpus)} device(s) detected")
        except RuntimeError as e:
            logger.warning(f"GPU configuration error: {e}")
    else:
        logger.info("No GPU detected. Training will use CPU.")


def log_config(config_dict: Dict[str, Any]) -> None:
    """Log configuration parameters."""
    logger.info("\n" + "="*60)
    logger.info("CONFIGURATION PARAMETERS")
    logger.info("="*60)
    for key, value in config_dict.items():
        logger.info(f"{key}: {value}")


if __name__ == "__main__":
    # Quick test
    logging.basicConfig(level=logging.INFO)
    logger.info("Utilities module loaded successfully")
