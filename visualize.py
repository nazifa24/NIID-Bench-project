import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
import os

def plot_client_distribution(client_datasets, num_classes, max_clients=20, save_path='./results'):
    """
    Visualize data distribution across clients
    Args:
        client_datasets: List of client datasets (Subset objects)
        num_classes: Number of classes in dataset
        max_clients: Maximum clients to display (for readability)
        save_path: Directory to save visualization
    """
    os.makedirs(save_path, exist_ok=True)
    
    # Prepare distribution matrix
    dist = np.zeros((min(len(client_datasets), max_clients), num_classes))
    for i, dataset in enumerate(client_datasets[:max_clients]):
        for _, label in dataset:
            dist[i][label] += 1

    # Create plot
    plt.figure(figsize=(12, 6))
    plt.imshow(dist.T, aspect='auto', cmap='Blues', norm=LogNorm(vmax=dist.max()))
    plt.colorbar(label='Samples per class (log scale)')
    plt.xlabel('Client ID')
    plt.ylabel('Class')
    plt.title('Client Data Distribution (First {} Clients)'.format(max_clients))
    
    # Save and close
    plt.savefig(os.path.join(save_path, 'client_distribution.png'), bbox_inches='tight', dpi=300)
    plt.close()

def plot_training_progress(metrics, save_path='./results'):
    """
    Plot training curves for accuracy/loss
    Args:
        metrics: Dict containing lists of metrics e.g.
                {'Test Accuracy': [acc1, acc2...], 
                 'Test Loss': [loss1, loss2...]}
        save_path: Directory to save visualization
    """
    os.makedirs(save_path, exist_ok=True)
    
    plt.figure(figsize=(10, 5))
    for metric_name, values in metrics.items():
        plt.plot(values, label=metric_name, linewidth=2)

    plt.xlabel('Communication Rounds', fontsize=12)
    plt.ylabel('Metric Value', fontsize=12)
    plt.title('Federated Learning Performance', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Save and close
    plt.savefig(os.path.join(save_path, 'training_progress.png'), bbox_inches='tight', dpi=300)
    plt.close()

def plot_class_imbalance(client_datasets, class_names, save_path='./results'):
    """
    Visualize class imbalance across clients
    Args:
        client_datasets: List of client datasets
        class_names: List of class names
        save_path: Directory to save visualization
    """
    os.makedirs(save_path, exist_ok=True)
    
    # Calculate class distributions
    class_counts = np.zeros((len(client_datasets), len(class_names)))
    for i, dataset in enumerate(client_datasets):
        for _, label in dataset:
            class_counts[i][label] += 1
    
    # Normalize and plot
    plt.figure(figsize=(12, 6))
    plt.boxplot(class_counts/class_counts.sum(axis=1)[:, None], labels=class_names)
    plt.xticks(rotation=45)
    plt.ylabel('Class Proportion per Client')
    plt.title('Class Imbalance Across Clients')
    plt.grid(True, axis='y', linestyle='--')
    
    # Save and close
    plt.savefig(os.path.join(save_path, 'class_imbalance.png'), bbox_inches='tight', dpi=300)
    plt.close()