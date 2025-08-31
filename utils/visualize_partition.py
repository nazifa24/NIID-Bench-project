import matplotlib.pyplot as plt
import numpy as np

def show_distribution(client_data):
    """Visualize data distribution across clients"""
    counts = [len(data) for data in client_data]
    plt.figure(figsize=(10,5))
    plt.bar(range(len(counts)), counts)
    plt.xlabel('Client ID')
    plt.ylabel('Number of samples')
    plt.title('Data Distribution Across Clients')
    plt.show()