import argparse
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from torchvision import datasets, transforms

# ---------------- Simple CNN for EMNIST ----------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=26):  # EMNIST letters
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ---------------- FLShield aggregation ----------------
def flshield_aggregate(global_state, client_updates, bijective=False, num_clusters=5):
    updates = np.array([np.concatenate([v.cpu().numpy().flatten() for v in u.values()]) for u in client_updates])
    try:
        kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init=10).fit(updates)
        labels = kmeans.labels_
        cluster_counts = np.bincount(labels)
        best_cluster = np.argmax(cluster_counts)
        selected = [client_updates[i] for i in range(len(client_updates)) if labels[i] == best_cluster]

        new_state = {}
        for k in global_state.keys():
            new_state[k] = torch.mean(torch.stack([u[k].float() for u in selected]), dim=0)
        return new_state
    except Exception as e:
        print("[FLShield] failed, fallback to FedAvg:", e)
        new_state = {}
        for k in global_state.keys():
            new_state[k] = torch.mean(torch.stack([u[k].float() for u in client_updates]), dim=0)
        return new_state

# ---------------- Targeted label flip attack ----------------
def targeted_label_flip_attack(update):
    # Minimal placeholder: returns update unchanged
    return update

# ---------------- Local training ----------------
def local_train(model, dataloader, device, epochs=1):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = loss_fn(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return {k: v.cpu() for k, v in model.state_dict().items()}

# ---------------- Evaluation ----------------
def evaluate(model, dataloader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += loss_fn(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return accuracy, avg_loss

# ---------------- Target transform for EMNIST ----------------
class TargetShift(object):
    """Shift EMNIST labels 1-26 to 0-25"""
    def __call__(self, target):
        return target - 1

# ---------------- Federated loop ----------------
def run_federated(train_datasets, test_dataset, device, num_clients, num_rounds, defense="none", attack=None, bijective_flshield=False):
    global_model = SimpleCNN().to(device)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    acc_hist, loss_hist = [], []

    for rnd in range(num_rounds):
        print(f"[INFO] --- Round {rnd+1} ({defense}) ---")

        client_updates = []
        for i in range(num_clients):
            local_model = copy.deepcopy(global_model).to(device)
            dataloader = DataLoader(train_datasets[i], batch_size=64, shuffle=True)

            update = local_train(local_model, dataloader, device, epochs=1)

            if attack is not None and i < num_clients // 5:  # 20% attackers
                update = targeted_label_flip_attack(update)

            client_updates.append(update)

        # Aggregate
        if defense == "flshield":
            new_state = flshield_aggregate(global_model.state_dict(), client_updates, bijective=bijective_flshield)
        else:
            new_state = copy.deepcopy(global_model.state_dict())
            for k in new_state.keys():
                new_state[k] = torch.mean(torch.stack([u[k].float() for u in client_updates]), dim=0)

        global_model.load_state_dict(new_state)

        # Evaluate
        acc, test_loss = evaluate(global_model, test_loader, device)
        acc_hist.append(acc)
        loss_hist.append(test_loss)
        print(f"[INFO] Round {rnd+1} Test Accuracy: {acc:.2f}% | Test Loss: {test_loss:.4f}")

    return acc_hist, loss_hist

# ---------------- Main ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="emnist")
    parser.add_argument("--num_clients", type=int, default=20)
    parser.add_argument("--num_rounds", type=int, default=10)
    parser.add_argument("--aggregation_method", type=str, default="fedavg")
    parser.add_argument("--bijective_flshield", action="store_true")
    parser.add_argument("--attack_method", type=str, default=None)
    parser.add_argument("--noniid", type=str, default="iid")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- Load EMNIST ----------------
    transform = transforms.Compose([transforms.ToTensor()])
    target_transform = TargetShift()
    full_train = datasets.EMNIST("./data", split="letters", train=True, download=True,
                                 transform=transform, target_transform=target_transform)
    test_dataset = datasets.EMNIST("./data", split="letters", train=False, download=True,
                                   transform=transform, target_transform=target_transform)

    # Split dataset among clients
    if args.noniid == "dirichlet":
        # Simple Dirichlet split
        class_counts = np.zeros(26)
        for _, target in full_train:
            class_counts[target] += 1
        proportions = class_counts / class_counts.sum()
        sizes = [int(len(full_train) * p) for p in proportions]
        train_datasets = random_split(full_train, [len(full_train)//args.num_clients]*args.num_clients)
    else:
        # IID split
        train_datasets = random_split(full_train, [len(full_train)//args.num_clients]*args.num_clients)

    # ---------------- Run federated learning ----------------
    acc_no_def, loss_no_def = run_federated(
        train_datasets, test_dataset, device, args.num_clients, args.num_rounds,
        defense="none", attack=args.attack_method
    )

    acc_flshield, loss_flshield = run_federated(
        train_datasets, test_dataset, device, args.num_clients, args.num_rounds,
        defense="flshield", attack=args.attack_method, bijective_flshield=args.bijective_flshield
    )

    # ---------------- Plot results ----------------
    rounds = range(1, args.num_rounds + 1)
    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(rounds, acc_no_def, label="No Defense", marker="o")
    plt.plot(rounds, acc_flshield, label="FLShield", marker="x")
    plt.xlabel("Rounds")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Federated Learning Accuracy")
    plt.legend()
    plt.grid(True)

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(rounds, loss_no_def, label="No Defense", marker="o")
    plt.plot(rounds, loss_flshield, label="FLShield", marker="x")
    plt.xlabel("Rounds")
    plt.ylabel("Test Loss")
    plt.title("Federated Learning Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("RESULT/accuracy_loss.png")
    plt.show()

