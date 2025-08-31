import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import Dataset, Subset
import torch

def get_dataset(args, split=None):
    """Load and return the specified dataset with appropriate transforms"""
    if args.dataset == 'fashionmnist':
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        
        train_data = datasets.FashionMNIST(
            root='./data',
            train=True,
            download=True,
            transform=transform_train
        )
        test_data = datasets.FashionMNIST(
            root='./data',
            train=False,
            download=True,
            transform=transform_test
        )
        
        args.class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                          'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
        args.num_classes = 10
        
    elif args.dataset == 'cifar10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_data = datasets.CIFAR10('./data', train=True, download=True, transform=transform)
        test_data = datasets.CIFAR10('./data', train=False, transform=transform)
        args.num_classes = 10

    elif args.dataset == 'emnist':
        if split is None:
            split = 'byclass'
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        train_data = datasets.EMNIST(root='./data', split=split, train=True, download=True, transform=transform)
        test_data = datasets.EMNIST(root='./data', split=split, train=False, download=True, transform=transform)
        train_data.targets = np.array(train_data.targets)
        test_data.targets = np.array(test_data.targets)
        args.num_classes = 47 if split == 'byclass' else 26 if split == 'letters' else 10

    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}. Available: cifar10, fashionmnist, emnist")

    return train_data, test_data

def dirichlet_partition(dataset, num_clients, alpha=0.5, seed=None):
    """Non-IID partitioning using Dirichlet distribution"""
    if seed is not None:
        np.random.seed(seed)

    labels = np.array(dataset.targets)
    idxs = np.arange(len(dataset))
    client_idxs = [[] for _ in range(num_clients)]

    for class_idx in np.unique(labels):
        class_idxs = idxs[labels == class_idx]
        np.random.shuffle(class_idxs)

        while True:
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = proportions / proportions.sum()
            split_points = (np.cumsum(proportions) * len(class_idxs)).astype(int)[:-1]
            if len(split_points) > 0 and not np.any(split_points == 0):
                break

        split_idxs = np.split(class_idxs, split_points)

        for client_idx in range(num_clients):
            if client_idx < len(split_idxs):
                client_idxs[client_idx].extend(split_idxs[client_idx])

    for i in range(num_clients):
        np.random.shuffle(client_idxs[i])

    return client_idxs

def shards_partition(dataset, num_clients, shards_per_client=2, seed=None):
    """Pathological non-IID partitioning"""
    if seed is not None:
        np.random.seed(seed)

    num_shards = num_clients * shards_per_client
    num_images = len(dataset) // num_shards
    idxs = np.arange(num_shards * num_images)
    labels = np.array(dataset.targets)[:len(idxs)]

    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    shards = [idxs[i * num_images: (i + 1) * num_images] for i in range(num_shards)]
    np.random.shuffle(shards)

    client_idxs = []
    for i in range(num_clients):
        client_idxs.append(np.concatenate(
            shards[i * shards_per_client: (i + 1) * shards_per_client]
        ))

    return client_idxs

def get_client_datasets(args, train_data):
    """Return partitioned client datasets based on specified partitioning method"""
    if args.partition_method == 'dirichlet':
        client_idxs = dirichlet_partition(
            train_data,
            args.num_clients,
            alpha=args.alpha,
            seed=args.seed
        )
    elif args.partition_method == 'shards':
        client_idxs = shards_partition(
            train_data,
            args.num_clients,
            shards_per_client=args.shards_per_client,
            seed=args.seed
        )
    else:  # IID
        idxs = np.random.permutation(len(train_data))
        client_idxs = np.array_split(idxs, args.num_clients)

    return [Subset(train_data, idxs) for idxs in client_idxs]




