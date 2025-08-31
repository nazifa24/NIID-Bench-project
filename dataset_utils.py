# dataset_utils.py
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms
import numpy as np

# ---------------------
# Helper: split dataset IID
# ---------------------
def iid_split(dataset, num_clients):
    data_size = len(dataset) // num_clients
    subsets = []
    for i in range(num_clients):
        start = i * data_size
        end = (i + 1) * data_size if i != num_clients - 1 else len(dataset)
        subsets.append(Subset(dataset, range(start, end)))
    return subsets


# ---------------------
# Helper: split dataset Non-IID (Dirichlet)
# ---------------------
def dirichlet_split(dataset, num_clients, alpha=0.5):
    targets = np.array(dataset.targets)
    num_classes = len(np.unique(targets))
    idx_by_class = [np.where(targets == i)[0] for i in range(num_classes)]

    client_indices = [[] for _ in range(num_clients)]
    for c, idx_c in enumerate(idx_by_class):
        np.random.shuffle(idx_c)
        proportions = np.random.dirichlet(alpha=[alpha]*num_clients)
        proportions = (np.cumsum(proportions) * len(idx_c)).astype(int)
        start = 0
        for i in range(num_clients):
            end = proportions[i]
            client_indices[i].extend(idx_c[start:end])
            start = end

    return [Subset(dataset, indices) for indices in client_indices]


# ---------------------
# Load EMNIST
# ---------------------
def load_emnist(num_clients, noniid_type="iid"):
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.EMNIST(root="./data", split="letters", train=True, download=True, transform=transform)
    test_dataset = datasets.EMNIST(root="./data", split="letters", train=False, download=True, transform=transform)

    if noniid_type == "iid":
        train_datasets = iid_split(train_dataset, num_clients)
    elif noniid_type == "dirichlet":
        train_datasets = dirichlet_split(train_dataset, num_clients)
    else:
        raise ValueError(f"Unknown noniid_type: {noniid_type}")

    # Logging client sizes
    for i, d in enumerate(train_datasets):
        print(f"[INFO] Client {i} samples: {len(d)}")

    return train_datasets, test_dataset


# ---------------------
# General dispatcher
# ---------------------
def load_datasets(dataset_name, num_clients, noniid="iid"):
    dataset_name = dataset_name.lower()
    if dataset_name == "emnist":
        return load_emnist(num_clients, noniid_type=noniid)
    else:
        raise NotImplementedError(f"{dataset_name} not implemented yet")
