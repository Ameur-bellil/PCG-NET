"""
Training pipeline for heart sound classification model
"""

import numpy as np
import keras
from sklearn.model_selection import train_test_split
from keras.callbacks import EarlyStopping, ModelCheckpoint

from config import (
    CLASSES, BATCH_SIZE, EPOCHS, SEED, TRAIN_SPLIT, 
    CLASS_WEIGHT, MODEL_PATH
)
from data_loader import load_dataset
from model import create_model


def prepare_data(x_data, y_data):
    """
    Split data and apply one-hot encoding
    
    Args:
        x_data: Feature data
        y_data: Labels
    
    Returns:
        Tuple of (x_train, x_val, x_test, y_train, y_val, y_test)
    """
    # Split data into Train, Validation and Test
    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, 
        train_size=TRAIN_SPLIT, 
        random_state=SEED, 
        shuffle=True
    )
    
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, 
        train_size=TRAIN_SPLIT, 
        random_state=SEED, 
        shuffle=True
    )
    
    # One-Hot encoding for classes
    y_train = np.array(keras.utils.to_categorical(y_train, len(CLASSES)))
    y_test = np.array(keras.utils.to_categorical(y_test, len(CLASSES)))
    y_val = np.array(keras.utils.to_categorical(y_val, len(CLASSES)))

    print(f"Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")
    
    return x_train, x_val, x_test, y_train, y_val, y_test


def train_model(model, x_train, y_train, x_val, y_val):
    """
    Train the model with callbacks
    
    Args:
        model: Compiled Keras model
        x_train: Training features
        y_train: Training labels
        x_val: Validation features
        y_val: Validation labels
    
    Returns:
        Training history
    """
    # Define callbacks
    early_stop = EarlyStopping(
        monitor='val_recall',
        patience=15,
        mode="max",
        verbose=1
    )
    
    checkpoint = ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor='val_recall',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        x_train, y_train, 
        batch_size=BATCH_SIZE, 
        epochs=EPOCHS,
        validation_data=(x_val, y_val),
        callbacks=[early_stop, checkpoint],
        class_weight=CLASS_WEIGHT,
        verbose=1
    )
    
    return history


def main():
    """Main training pipeline"""
    print("=" * 60)
    print("Heart Sound Classification Training Pipeline")
    print("=" * 60)
    
    # Load dataset
    x_data, y_data, x_val_full, y_val_full = load_dataset(
        train_healthy_path="heart_sound/train/healthy/",
        train_unhealthy_path="heart_sound/train/unhealthy/",
        val_healthy_path="heart_sound/val/healthy/",
        val_unhealthy_path="heart_sound/val/unhealthy/"
    )
    
    # Prepare data with train/val/test split
    x_train, x_val, x_test, y_train, y_val, y_test = prepare_data(x_data, y_data)
    
    # Create model
    print("\nCreating model...")
    model = create_model()
    model.summary()
    
    # Train model
    history = train_model(model, x_train, y_train, x_val, y_val)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    scores = model.evaluate(x_test, y_test, verbose=1)
    print(f"\nTest Results:")
    print(f"  Loss: {scores[0]:.4f}")
    print(f"  AUC: {scores[1]:.4f}")
    print(f"  PR AUC: {scores[2]:.4f}")
    print(f"  Recall: {scores[3]:.4f}")
    print(f"  Precision: {scores[4]:.4f}")
    
    print(f"\nModel saved to: {MODEL_PATH}")

    # Save training history for later visualization
    print("\nSaving training history...")
    np.save('training_history.npy', history.history)
    print("✅ Training history saved to: training_history.npy")

    # Automatically generate visualizations
    print("\n" + "="*60)
    print("Generating visualizations...")
    print("="*60)

    try:
        from evaluate import create_all_visualizations
        create_all_visualizations(history, model, x_test, y_test, output_dir='results')
        print("\n✅ All visualizations created successfully!")
    except Exception as e:
        print(f"\n⚠️  Could not generate visualizations automatically: {e}")
        print("You can generate them manually by running: python visualize_results.py")

    print("\nTraining complete!")

    return history, model


if __name__ == "__main__":
    main()
