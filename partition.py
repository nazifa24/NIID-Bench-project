import os
import numpy as np
import random
import argparse
import csv
from torchvision.datasets import FashionMNIST, CIFAR10, SVHN
from torch.utils.data import Dataset

from datasets import mkdirs

def partition_data(dataset, class_id, K, partition, n_parties, beta, seed):
    np.random.seed(seed)
    random.seed(seed)

    # Handle PyTorch datasets (FashionMNIST/CIFAR-10/SVHN)
    if isinstance(dataset, Dataset):
        if isinstance(dataset, SVHN):
            y_train = np.array(dataset.labels)  # SVHN labels are in 'labels'
        else:
            y_train = np.array(dataset.targets)  # FashionMNIST and CIFAR10 labels are in 'targets'
        n_train = len(dataset)
    # Handle CSV/numpy arrays (legacy credit card data)
    else:
        y_train = dataset[:, class_id]
        n_train = dataset.shape[0]

    if partition == "homo":
        idxs = np.random.permutation(n_train)
        batch_idxs = np.array_split(idxs, n_parties)
        net_dataidx_map = {i: batch_idxs[i] for i in range(n_parties)}

    elif partition == "noniid-labeldir":
        min_size = 0
        min_require_size = 10
        net_dataidx_map = {}

        while min_size < min_require_size:
            idx_batch = [[] for _ in range(n_parties)]
            for k in range(K):
                idx_k = np.where(y_train == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(beta, n_parties))
                proportions = np.array([p * (len(idx_j) < n_train / n_parties) for p, idx_j in zip(proportions, idx_batch)])
                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
                min_size = min([len(idx_j) for idx_j in idx_batch])

        for j in range(n_parties):
            np.random.shuffle(idx_batch[j])
            net_dataidx_map[j] = idx_batch[j]

    elif partition.startswith("noniid-#label"):
        num = int(partition.split("#label")[1])
        times = [0] * K
        contain = []
        for i in range(n_parties):
            current = [i % K]
            times[i % K] += 1
            j = 1
            while j < num:
                ind = random.randint(0, K-1)
                if ind not in current:
                    j += 1
                    current.append(ind)
                    times[ind] += 1
            contain.append(current)
        net_dataidx_map = {i: np.array([], dtype=np.int64) for i in range(n_parties)}
        for i in range(K):
            idx_k = np.where(y_train == i)[0]
            np.random.shuffle(idx_k)
            split = np.array_split(idx_k, times[i])
            ids = 0
            for j in range(n_parties):
                if i in contain[j]:
                    net_dataidx_map[j] = np.append(net_dataidx_map[j], split[ids])
                    ids += 1

    elif partition == "iid-diff-quantity":
        idxs = np.random.permutation(n_train)
        proportions = np.random.dirichlet(np.repeat(beta, n_parties))
        proportions = (np.cumsum(proportions) * len(idxs)).astype(int)[:-1]
        batch_idxs = np.split(idxs, proportions)
        net_dataidx_map = {i: batch_idxs[i].tolist() for i in range(n_parties)}

    return net_dataidx_map

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='fashionmnist', choices=['fashionmnist', 'cifar10', 'svhn', 'creditcard'], 
                        help='Dataset name (fashionmnist/cifar10/svhn/creditcard)')
    parser.add_argument('--partition', type=str, default='noniid-labeldir', 
                        help='Partition strategy: homo, noniid-labeldir, noniid-#labelX, iid-diff-quantity')
    parser.add_argument('--n_parties', type=int, default=10, help='Number of clients')
    parser.add_argument('--init_seed', type=int, default=0, help='Random seed')
    parser.add_argument('--datadir', type=str, default='./data', help='Data directory')
    parser.add_argument('--outputdir', type=str, default='./data/partitions', help='Output directory for partitions')
    parser.add_argument('--beta', type=float, default=0.5, help='Dirichlet distribution parameter (for non-iid)')
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = get_args()
    mkdirs(args.outputdir)

    # Load dataset
    if args.dataset == 'svhn':
        from torchvision.datasets import SVHN
        dataset = SVHN(root=args.datadir, split='train', download=True)
        num_class = 10
        class_id = None  # SVHN labels are in dataset.labels
    elif args.dataset in ['fashionmnist', 'cifar10']:
        DatasetClass = FashionMNIST if args.dataset == 'fashionmnist' else CIFAR10
        dataset = DatasetClass(root=args.datadir, train=True, download=True)
        num_class = 10
        class_id = None  # Labels are in dataset.targets
    else:  # CSV data (credit card)
        dataset = []
        with open(args.datadir, 'r') as csvfile:
            reader = csv.reader(csvfile)
            header = next(reader)
            for row in reader:
                dataset.append([float(x) if '.' in x else int(x) for x in row])
        dataset = np.array(dataset)
        class_id = header.index('Class') if 'Class' in header else 0
        num_class = int(np.max(dataset[:, class_id])) + 1

    # Partition data
    net_dataidx_map = partition_data(
        dataset=dataset,
        class_id=class_id,
        K=num_class,
        partition=args.partition,
        n_parties=args.n_parties,
        beta=args.beta,
        seed=args.init_seed
    )

    # Save partitions
    for i in range(args.n_parties):
        if args.dataset in ['fashionmnist', 'cifar10', 'svhn']:
            np.save(os.path.join(args.outputdir, f'{args.dataset}_client_{i}.npy'), net_dataidx_map[i])
        else:
            with open(os.path.join(args.outputdir, f'client_{i}.csv'), 'w') as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(dataset[net_dataidx_map[i]])
    print(f"Partitioning complete! Results saved to {args.outputdir}")


            
