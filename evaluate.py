"""
Evaluation and visualization utilities for heart sound classification
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_curve, roc_auc_score, precision_recall_curve,
    average_precision_score
)
import pandas as pd
from keras.models import load_model

from config import THRESHOLD, MODEL_PATH, CLASSES


def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training history (loss and metrics)
    
    Args:
        history: Keras training history object
        save_path: Path to save the figure
    """
    losses = pd.DataFrame(history.history)
    
    # Create figure with 4 subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Plot 1: Loss
    axes[0, 0].plot(losses['loss'], label='Train Loss', linewidth=2)
    axes[0, 0].plot(losses['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Plot 2: AUC
    if 'auc' in losses.columns:
        axes[0, 1].plot(losses['auc'], label='Train AUC', linewidth=2)
        axes[0, 1].plot(losses['val_auc'], label='Val AUC', linewidth=2)
        axes[0, 1].set_title('Model AUC (ROC)', fontsize=14, fontweight='bold')
        axes[0, 1].set_ylabel('AUC')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

    # Plot 3: Precision & Recall
    if 'precision' in losses.columns:
        axes[1, 0].plot(losses['precision'], label='Train Precision', linewidth=2)
        axes[1, 0].plot(losses['val_precision'], label='Val Precision', linewidth=2)
        axes[1, 0].plot(losses['recall'], label='Train Recall', linewidth=2, linestyle='--')
        axes[1, 0].plot(losses['val_recall'], label='Val Recall', linewidth=2, linestyle='--')
        axes[1, 0].set_title('Precision & Recall', fontsize=14, fontweight='bold')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)

    # Plot 4: PR-AUC
    if 'pr_auc' in losses.columns:
        axes[1, 1].plot(losses['pr_auc'], label='Train PR-AUC', linewidth=2)
        axes[1, 1].plot(losses['val_pr_auc'], label='Val PR-AUC', linewidth=2)
        axes[1, 1].set_title('Precision-Recall AUC', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylabel('PR-AUC')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Training history saved to: {save_path}")
    plt.close()


def evaluate_model(model, x_test, y_test, threshold=THRESHOLD):
    """
    Evaluate model and generate metrics
    
    Args:
        model: Trained Keras model
        x_test: Test features
        y_test: Test labels (one-hot encoded)
        threshold: Classification threshold
    
    Returns:
        Dictionary containing evaluation metrics
    """
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)

    # Make predictions
    y_pred_proba = model.predict(x_test, batch_size=5, verbose=0)
    y_prob = y_pred_proba[:, 1]
    
    # Apply threshold
    y_pred = (y_prob >= threshold).astype(int)
    y_true = y_test.argmax(axis=1)
    
    # Classification report
    target_names = ["Healthy", "Unhealthy"]
    print("\n📊 Classification Report:")
    print("-"*60)
    print(classification_report(y_true, y_pred, target_names=target_names))
    
    # Confusion matrix
    conf_matrix = confusion_matrix(y_true, y_pred)
    
    # Calculate metrics
    auc_score = roc_auc_score(y_true, y_prob)
    avg_precision = average_precision_score(y_true, y_prob)

    # Print summary
    print("\n📈 Performance Summary:")
    print("-"*60)
    print(f"🎯 AUC-ROC Score:        {auc_score:.4f}")
    print(f"🎯 Average Precision:    {avg_precision:.4f}")
    print(f"🎯 Threshold:            {threshold}")
    print("\n📉 Confusion Matrix:")
    print(f"    TN: {conf_matrix[0,0]:4d}  |  FP: {conf_matrix[0,1]:4d}")
    print(f"    FN: {conf_matrix[1,0]:4d}  |  TP: {conf_matrix[1,1]:4d}")
    print("="*60 + "\n")

    return {
        'y_pred': y_pred,
        'y_prob': y_prob,
        'y_true': y_true,
        'conf_matrix': conf_matrix,
        'auc_score': auc_score,
        'avg_precision': avg_precision
    }


def plot_confusion_matrix(conf_matrix, save_path='confusion_matrix.png'):
    """
    Plot confusion matrix
    
    Args:
        conf_matrix: Confusion matrix array
        save_path: Path to save the figure
    """
    plt.figure(figsize=(8, 6))

    # Calculate percentages
    conf_matrix_percent = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis] * 100

    # Create annotations with both count and percentage
    annot = np.empty_like(conf_matrix, dtype=object)
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            annot[i, j] = f'{conf_matrix[i, j]}\n({conf_matrix_percent[i, j]:.1f}%)'

    sns.heatmap(conf_matrix, annot=annot, fmt='', cmap='Blues', cbar=True,
                xticklabels=['Predicted Healthy', 'Predicted Unhealthy'],
                yticklabels=['Actual Healthy', 'Actual Unhealthy'],
                linewidths=2, linecolor='black')

    plt.xlabel("Predicted Label", fontsize=12, fontweight='bold')
    plt.ylabel("True Label", fontsize=12, fontweight='bold')
    plt.title("Confusion Matrix", fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Confusion matrix saved to: {save_path}")
    plt.close()


def plot_roc_curve(y_true, y_prob, auc_score, save_path='roc_curve.png'):
    """
    Plot ROC curve
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        auc_score: AUC score
        save_path: Path to save the figure
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc_score:.4f})",
             linewidth=3, color='darkblue')
    plt.plot([0, 1], [0, 1], linestyle='--', color='red',
             label='Random Classifier', linewidth=2)

    plt.xlabel("False Positive Rate", fontsize=12, fontweight='bold')
    plt.ylabel("True Positive Rate (Recall/Sensitivity)", fontsize=12, fontweight='bold')
    plt.title("ROC Curve - Heart Sound Classification", fontsize=14, fontweight='bold', pad=20)
    plt.legend(fontsize=11, loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ ROC curve saved to: {save_path}")
    plt.close()


def plot_precision_recall_curve(y_true, y_prob, avg_precision, save_path='precision_recall_curve.png'):
    """
    Plot Precision-Recall curve

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        avg_precision: Average precision score
        save_path: Path to save the figure
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    plt.figure(figsize=(8, 8))
    plt.plot(recall, precision,
             label=f"PR Curve (AP = {avg_precision:.4f})",
             linewidth=3, color='darkgreen')

    # Baseline (random classifier)
    baseline = y_true.sum() / len(y_true)
    plt.plot([0, 1], [baseline, baseline], linestyle='--',
             color='red', label=f'Random Classifier (AP = {baseline:.4f})',
             linewidth=2)

    plt.xlabel("Recall (Sensitivity)", fontsize=12, fontweight='bold')
    plt.ylabel("Precision", fontsize=12, fontweight='bold')
    plt.title("Precision-Recall Curve", fontsize=14, fontweight='bold', pad=20)
    plt.legend(fontsize=11, loc='best')
    plt.grid(alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Precision-Recall curve saved to: {save_path}")
    plt.close()


def plot_prediction_distribution(y_true, y_prob, save_path='prediction_distribution.png'):
    """
    Plot distribution of predicted probabilities

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        save_path: Path to save the figure
    """
    plt.figure(figsize=(10, 6))

    # Separate by true class
    healthy_probs = y_prob[y_true == 0]
    unhealthy_probs = y_prob[y_true == 1]

    plt.hist(healthy_probs, bins=50, alpha=0.6, label='True Healthy', color='green', edgecolor='black')
    plt.hist(unhealthy_probs, bins=50, alpha=0.6, label='True Unhealthy', color='red', edgecolor='black')

    plt.axvline(x=THRESHOLD, color='black', linestyle='--', linewidth=2, label=f'Threshold = {THRESHOLD}')

    plt.xlabel("Predicted Probability (Unhealthy)", fontsize=12, fontweight='bold')
    plt.ylabel("Frequency", fontsize=12, fontweight='bold')
    plt.title("Distribution of Predicted Probabilities", fontsize=14, fontweight='bold', pad=20)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Prediction distribution saved to: {save_path}")
    plt.close()


def create_all_visualizations(history, model, x_test, y_test, output_dir='results'):
    """
    Create all evaluation visualizations

    Args:
        history: Training history
        model: Trained model
        x_test: Test features
        y_test: Test labels
        output_dir: Directory to save results
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "🎨"*30)
    print("CREATING ALL VISUALIZATIONS")
    print("🎨"*30 + "\n")

    # Plot training history
    plot_training_history(history, f'{output_dir}/training_history.png')

    # Evaluate model
    results = evaluate_model(model, x_test, y_test)

    # Create all plots
    plot_confusion_matrix(results['conf_matrix'], f'{output_dir}/confusion_matrix.png')
    plot_roc_curve(results['y_true'], results['y_prob'], results['auc_score'], f'{output_dir}/roc_curve.png')
    plot_precision_recall_curve(results['y_true'], results['y_prob'], results['avg_precision'], f'{output_dir}/precision_recall_curve.png')
    plot_prediction_distribution(results['y_true'], results['y_prob'], f'{output_dir}/prediction_distribution.png')

    print("\n" + "✅"*30)
    print(f"ALL VISUALIZATIONS SAVED IN: {output_dir}/")
    print("✅"*30 + "\n")

    return results


def main():
    """Main evaluation pipeline"""
    print("=" * 60)
    print("Heart Sound Classification Evaluation")
    print("=" * 60)
    
    # Load model
    print(f"\nLoading model from: {MODEL_PATH}")
    model = load_model(MODEL_PATH)
    
    # Note: You need to provide test data
    print("\nNote: Please load your test data using data_loader.py")
    print("Example usage in your script:")
    print("  from data_loader import load_dataset")
    print("  from train import prepare_data")
    print("  # Load and prepare your data...")


if __name__ == "__main__":
    main()
