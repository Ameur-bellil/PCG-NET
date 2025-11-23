"""
Utility functions for the heart sound classification project
"""
import os
import json
import torch
import numpy as np
from datetime import datetime


def count_parameters(model):
    """Count total and trainable parameters in a model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def save_checkpoint(model, optimizer, epoch, metrics, path):
    """Save model checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'timestamp': datetime.now().isoformat()
    }, path)


def load_checkpoint(model, path, optimizer=None, device='cpu'):
    """Load model checkpoint"""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint


def print_training_info(model, train_loader, val_loader, config):
    """Print training information"""
    total_params, trainable_params = count_parameters(model)

    print("\n" + "="*70)
    print("TRAINING INFORMATION")
    print("="*70)
    print(f"Model Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    print(f"\nDataset:")
    print(f"  Training samples: {len(train_loader.dataset)}")
    print(f"  Validation samples: {len(val_loader.dataset)}")
    print(f"  Training batches: {len(train_loader)}")
    print(f"  Validation batches: {len(val_loader)}")
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("="*70 + "\n")


def format_time(seconds):
    """Format seconds to human readable time"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def get_class_distribution(dataset):
    """Get class distribution from dataset"""
    labels = dataset.labels
    unique, counts = np.unique(labels, return_counts=True)
    distribution = dict(zip(unique, counts))
    return distribution


def create_experiment_dir(base_dir, experiment_name):
    """Create directory for experiment results"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def save_experiment_config(config_dict, save_path):
    """Save experiment configuration to JSON"""
    with open(save_path, 'w') as f:
        json.dump(config_dict, f, indent=4)


def load_experiment_config(config_path):
    """Load experiment configuration from JSON"""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config

