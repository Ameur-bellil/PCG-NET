"""
Main script for training heart sound classification models
"""
import os
import torch
import argparse
import json
from datetime import datetime

import config
from dataset import get_data_loaders, calculate_class_weights
from models import get_model
from trainer import Trainer, Evaluator, plot_training_history, plot_confusion_matrix, plot_roc_curve


def train_model(args):
    """Main training function"""

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create results directory with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_dir = os.path.join(config.RESULTS_DIR, f"{args.model}_{timestamp}")
    os.makedirs(result_dir, exist_ok=True)
    print(f"Results will be saved to: {result_dir}")

    # Load data
    print("\n" + "="*60)
    print("LOADING DATA")
    print("="*60)
    train_loader, val_loader = get_data_loaders(
        train_dir=config.TRAIN_DIR,
        val_dir=config.VAL_DIR,
        batch_size=args.batch_size,
        feature_type=args.feature_type,
        sample_rate=config.SAMPLE_RATE,
        duration=config.DURATION,
        num_workers=args.num_workers
    )

    # Calculate class weights for imbalanced dataset
    class_weights = calculate_class_weights(train_loader.dataset)
    print(f"\nClass weights: {class_weights}")

    # Create model
    print("\n" + "="*60)
    print(f"CREATING MODEL: {args.model.upper()}")
    print("="*60)
    model = get_model(args.model, num_classes=config.NUM_CLASSES)
    print(model)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create trainer
    trainer_config = {
        'learning_rate': args.learning_rate,
        'early_stopping_patience': args.patience
    }
    trainer = Trainer(model, train_loader, val_loader, device, trainer_config)

    # Set class weights if using weighted loss
    if args.use_class_weights:
        trainer.set_class_weights(class_weights)
        print("Using weighted loss for imbalanced classes")

    # Train model
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)
    model_save_path = os.path.join(result_dir, 'best_model.pth')
    history = trainer.train(num_epochs=args.epochs, save_path=model_save_path)

    # Plot training history
    plot_training_history(history, save_path=os.path.join(result_dir, 'training_history.png'))

    # Save training history
    with open(os.path.join(result_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=4)

    # Evaluate on validation set
    print("\n" + "="*60)
    print("EVALUATION ON VALIDATION SET")
    print("="*60)
    evaluator = Evaluator(model, val_loader, device)
    metrics, preds, labels, probs = evaluator.evaluate()
    evaluator.print_metrics(metrics)
    evaluator.save_metrics(metrics, os.path.join(result_dir, 'metrics.json'))

    # Plot confusion matrix
    plot_confusion_matrix(metrics['confusion_matrix'],
                         save_path=os.path.join(result_dir, 'confusion_matrix.png'))

    # Plot ROC curve
    plot_roc_curve(labels, probs, save_path=os.path.join(result_dir, 'roc_curve.png'))

    # Save configuration
    config_dict = {
        'model': args.model,
        'feature_type': args.feature_type,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'sample_rate': config.SAMPLE_RATE,
        'duration': config.DURATION,
        'n_mfcc': config.N_MFCC,
        'n_mels': config.N_MELS,
        'use_class_weights': args.use_class_weights,
        'best_val_loss': trainer.best_val_loss,
        'final_metrics': {k: float(v) if not isinstance(v, (list, dict)) else v
                         for k, v in metrics.items() if k != 'confusion_matrix'}
    }

    with open(os.path.join(result_dir, 'config.json'), 'w') as f:
        json.dump(config_dict, f, indent=4)

    print(f"\n✓ All results saved to: {result_dir}")
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Train heart sound classification model')

    # Model parameters
    parser.add_argument('--model', type=str, default='cnn2d',
                       choices=['cnn2d', 'cnn1d', 'crnn', 'resnet'],
                       help='Model architecture to use')
    parser.add_argument('--feature_type', type=str, default='mel_spectrogram',
                       choices=['mfcc', 'mel_spectrogram', 'combined'],
                       help='Type of features to extract')

    # Training parameters
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs to train')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience')
    parser.add_argument('--use_class_weights', action='store_true',
                       help='Use class weights for imbalanced dataset')

    # Other parameters
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of workers for data loading')

    args = parser.parse_args()

    # Train model
    train_model(args)


if __name__ == '__main__':
    main()

