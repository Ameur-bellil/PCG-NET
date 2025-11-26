"""
Complete visualization script for model results after training

Usage:
    python visualize_results.py
    
This script will:
1. Load the trained model
2. Load and prepare test data
3. Generate all visualizations (history, metrics, ROC, PR curves, etc.)
4. Save everything in a 'results/' folder
"""

import numpy as np
import os
from keras.models import load_model

from config import MODEL_PATH
from data_loader import load_dataset
from train import prepare_data
from evaluate import create_all_visualizations


def main():
    """
    Main function to visualize all results after training
    """
    print("\n" + "="*70)
    print(" 🎨 HEART SOUND CLASSIFICATION - RESULTS VISUALIZATION 🎨")
    print("="*70 + "\n")
    
    # Step 1: Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model file not found at {MODEL_PATH}")
        print("Please train the model first by running: python train.py")
        return
    
    print(f"✅ Model found: {MODEL_PATH}\n")
    
    # Step 2: Load the trained model
    print("📥 Loading trained model...")
    model = load_model(MODEL_PATH)
    print(f"✅ Model loaded successfully!")
    print(f"   Total parameters: {model.count_params():,}\n")
    
    # Step 3: Load dataset
    print("📥 Loading dataset...")
    x_data, y_data, x_val_full, y_val_full = load_dataset(
        train_healthy_path="heart_sound/train/healthy/",
        train_unhealthy_path="heart_sound/train/unhealthy/",
        val_healthy_path="heart_sound/val/healthy/",
        val_unhealthy_path="heart_sound/val/unhealthy/"
    )
    print(f"✅ Dataset loaded successfully!\n")
    
    # Step 4: Prepare data (get test set)
    print("🔧 Preparing data splits...")
    x_train, x_val, x_test, y_train, y_val, y_test = prepare_data(x_data, y_data)
    print(f"✅ Data prepared!")
    print(f"   Train: {len(y_train)} samples")
    print(f"   Val:   {len(y_val)} samples")
    print(f"   Test:  {len(y_test)} samples\n")
    
    # Step 5: Load training history if available
    history = None
    history_path = 'training_history.npy'
    if os.path.exists(history_path):
        print(f"📥 Loading training history from {history_path}...")
        history_data = np.load(history_path, allow_pickle=True).item()
        
        # Create a mock history object
        class MockHistory:
            def __init__(self, history_dict):
                self.history = history_dict
        
        history = MockHistory(history_data)
        print(f"✅ Training history loaded!\n")
    else:
        print(f"⚠️  Training history not found at {history_path}")
        print(f"   Only evaluation metrics will be generated.\n")
    
    # Step 6: Create all visualizations
    print("🎨 Creating visualizations...\n")
    
    if history is not None:
        results = create_all_visualizations(history, model, x_test, y_test, output_dir='results')
    else:
        # Just create evaluation visualizations without history
        from evaluate import (evaluate_model, plot_confusion_matrix, 
                            plot_roc_curve, plot_precision_recall_curve,
                            plot_prediction_distribution)
        
        os.makedirs('results', exist_ok=True)
        
        results = evaluate_model(model, x_test, y_test)
        plot_confusion_matrix(results['conf_matrix'], 'results/confusion_matrix.png')
        plot_roc_curve(results['y_true'], results['y_prob'], results['auc_score'], 'results/roc_curve.png')
        plot_precision_recall_curve(results['y_true'], results['y_prob'], 
                                   results['avg_precision'], 'results/precision_recall_curve.png')
        plot_prediction_distribution(results['y_true'], results['y_prob'], 
                                    'results/prediction_distribution.png')
    
    # Step 7: Summary
    print("\n" + "="*70)
    print(" 📊 VISUALIZATION COMPLETE!")
    print("="*70)
    print("\n📁 All results saved in: results/")
    print("\nGenerated files:")
    if history is not None:
        print("  ✅ training_history.png          - Training curves (loss, AUC, precision, recall)")
    print("  ✅ confusion_matrix.png          - Confusion matrix with percentages")
    print("  ✅ roc_curve.png                 - ROC curve with AUC score")
    print("  ✅ precision_recall_curve.png    - Precision-Recall curve")
    print("  ✅ prediction_distribution.png   - Distribution of predictions")
    
    print("\n📈 Model Performance Summary:")
    print(f"  🎯 AUC-ROC Score:     {results['auc_score']:.4f}")
    print(f"  🎯 Average Precision: {results['avg_precision']:.4f}")
    
    # Calculate additional metrics
    tn, fp, fn, tp = results['conf_matrix'].ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"  🎯 Accuracy:          {accuracy:.4f}")
    print(f"  🎯 Sensitivity:       {sensitivity:.4f} (Recall pour Unhealthy)")
    print(f"  🎯 Specificity:       {specificity:.4f} (Recall pour Healthy)")
    
    print("\n" + "="*70)
    print(" ✨ Done! Open the 'results/' folder to view all visualizations ✨")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

