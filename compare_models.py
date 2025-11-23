"""
Compare multiple trained models
"""
import os
import json
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from models import get_model
from dataset import get_data_loaders
from trainer import Evaluator
import config
import argparse


def load_model_results(result_dir):
    """Load metrics from a result directory"""
    metrics_path = os.path.join(result_dir, 'metrics.json')
    config_path = os.path.join(result_dir, 'config.json')

    if not os.path.exists(metrics_path):
        return None

    with open(metrics_path, 'r') as f:
        metrics = json.load(f)

    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config_data = json.load(f)
            metrics['model_name'] = config_data.get('model', 'unknown')

    return metrics


def compare_models(results_dir):
    """Compare all models in results directory"""
    all_results = []

    # Iterate through all subdirectories
    for subdir in os.listdir(results_dir):
        subdir_path = os.path.join(results_dir, subdir)
        if os.path.isdir(subdir_path):
            metrics = load_model_results(subdir_path)
            if metrics:
                metrics['experiment'] = subdir
                all_results.append(metrics)

    if not all_results:
        print("No results found in", results_dir)
        return

    # Create comparison dataframe
    comparison_data = []
    for result in all_results:
        comparison_data.append({
            'Experiment': result['experiment'],
            'Model': result.get('model_name', 'unknown'),
            'Accuracy': result.get('accuracy', 0),
            'Precision': result.get('precision', 0),
            'Recall': result.get('recall', 0),
            'F1-Score': result.get('f1_score', 0),
            'Sensitivity': result.get('sensitivity', 0),
            'Specificity': result.get('specificity', 0),
            'ROC-AUC': result.get('roc_auc', 0)
        })

    df = pd.DataFrame(comparison_data)

    # Print comparison table
    print("\n" + "="*100)
    print("MODEL COMPARISON")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100 + "\n")

    # Find best models
    print("Best Models by Metric:")
    print("-" * 50)
    for metric in ['Accuracy', 'F1-Score', 'Sensitivity', 'Specificity', 'ROC-AUC']:
        best_idx = df[metric].idxmax()
        print(f"{metric:15s}: {df.loc[best_idx, 'Model']:10s} ({df.loc[best_idx, metric]:.4f})")
    print()

    # Plot comparison
    plot_model_comparison(df, save_path=os.path.join(results_dir, 'model_comparison.png'))

    return df


def plot_model_comparison(df, save_path=None):
    """Plot comparison of models"""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Sensitivity', 'Specificity', 'ROC-AUC']

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Bar plot
    df_plot = df.set_index('Model')[metrics]
    df_plot.plot(kind='bar', ax=axes[0], width=0.8)
    axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Score')
    axes[0].set_xlabel('Model')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Radar plot for latest models
    if len(df) <= 5:
        ax = axes[1]
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]

        ax = plt.subplot(212, projection='polar')

        for idx, row in df.iterrows():
            values = row[metrics].tolist()
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=row['Model'])
            ax.fill(angles, values, alpha=0.15)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        ax.set_title('Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.grid(True)
    else:
        # Heatmap if many models
        df_heatmap = df.set_index('Model')[metrics]
        sns.heatmap(df_heatmap, annot=True, fmt='.3f', cmap='YlGnBu', ax=axes[1])
        axes[1].set_title('Performance Heatmap', fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Compare trained models')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory containing model results')
    parser.add_argument('--output', type=str, default='results/comparison.csv',
                       help='Output CSV file for comparison')

    args = parser.parse_args()

    if not os.path.exists(args.results_dir):
        print(f"Results directory not found: {args.results_dir}")
        return

    # Compare models
    df = compare_models(args.results_dir)

    if df is not None:
        # Save comparison to CSV
        df.to_csv(args.output, index=False)
        print(f"Comparison saved to {args.output}")


if __name__ == '__main__':
    import numpy as np
    main()

