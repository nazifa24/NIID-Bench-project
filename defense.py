import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader

# -------------------------
# Helpers to flatten and rebuild state_dict
# -------------------------
def flatten_weights(state_dict):
    """Flatten all tensors in a state_dict to a 1D numpy array."""
    return np.concatenate([p.cpu().numpy().flatten() for p in state_dict.values()])

def rebuild_state_dict(flat_array, template_state_dict):
    """Rebuild a state_dict from a flat numpy array, based on template_state_dict shapes."""
    rebuilt = {}
    idx = 0
    for k, v in template_state_dict.items():
        numel = v.numel()
        rebuilt[k] = torch.tensor(flat_array[idx:idx+numel]).view_as(v)
        idx += numel
    return rebuilt

# -------------------------
# Average weights helper
# -------------------------
def average_weights(local_weights):
    """Compute element-wise average of a list of state_dicts."""
    avg_w = {}
    for k in local_weights[0].keys():
        avg_w[k] = torch.mean(torch.stack([w[k].float() for w in local_weights]), dim=0)
    return avg_w

# -------------------------
# Trimmed Mean defense
# -------------------------
def trimmed_mean(local_weights, beta=0.1):
    try:
        stacked = np.stack([flatten_weights(w) for w in local_weights])
        lower = int(beta * len(local_weights))
        upper = len(local_weights) - lower
        if upper <= lower:
            lower, upper = 0, len(local_weights)
        trimmed = np.sort(stacked, axis=0)[lower:upper]
        avg = np.mean(trimmed, axis=0)
        return rebuild_state_dict(avg, local_weights[0])
    except Exception as e:
        print(f"[Trimmed Mean] Failed: {e}, falling back to simple average")
        return average_weights(local_weights)

# -------------------------
# Evaluation helper
# -------------------------
def evaluate(model, dataloader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    return correct / total

# -------------------------
# FLShield defense
# -------------------------
def flshield_defense(local_weights, global_model, val_dataset, num_clusters=5, bijective=False):
    """
    FLShield-style defense:
    - Cluster client updates.
    - Select best cluster by validation accuracy.
    - Return aggregated state_dict.
    - Supports bijective FLShield if bijective=True.
    """
    try:
        # Flatten client updates
        updates = np.array([flatten_weights(w) for w in local_weights])

        # Optionally apply bijective transformation (placeholder)
        if bijective:
            # Example: simple normalization or other bijective mapping
            updates = (updates - updates.mean(axis=0)) / (updates.std(axis=0) + 1e-8)

        # KMeans clustering
        kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init=10).fit(updates)
        labels = kmeans.labels_

        # Evaluate cluster representatives
        cluster_scores = []
        for c in range(num_clusters):
            members = [local_weights[i] for i in range(len(local_weights)) if labels[i] == c]
            if len(members) == 0:
                cluster_scores.append(-1)
                continue
            agg_w = average_weights(members)
            global_model.load_state_dict(agg_w)
            acc = evaluate(global_model, DataLoader(val_dataset, batch_size=256),
                           device=next(global_model.parameters()).device)
            cluster_scores.append(acc)

        best_cluster = np.argmax(cluster_scores)
        chosen = [local_weights[i] for i in range(len(local_weights)) if labels[i] == best_cluster]

        return average_weights(chosen)

    except Exception as e:
        print(f"[FLShield] Clustering failed: {e}, falling back to trimmed mean")
        return trimmed_mean(local_weights, beta=0.1)

# -------------------------
# Placeholder for other aggregators
# -------------------------
def geom_median(local_weights):
    # TODO: Implement geometric median aggregation
    return average_weights(local_weights)

def flame(local_weights):
    # TODO: Implement FLAME aggregation
    return average_weights(local_weights)

def afa(local_weights):
    # TODO: Implement AFA aggregation
    return average_weights(local_weights)

def foolsgold(local_weights):
    # TODO: Implement FoolsGold aggregation
    return average_weights(local_weights)
