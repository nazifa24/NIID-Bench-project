import torch

def minmax_attack(local_updates, global_model, extreme_value=10.0):
    """
    Args:
        local_updates: List of client updates (state_dicts)
        global_model: Current global model (state_dict)
        extreme_value: Scaling factor for malicious updates
    Returns:
        poisoned_updates: List of attacked client updates
    """
    poisoned_updates = []
    for update in local_updates:
        poisoned_update = {}
        for key in update.keys():
            # Flip and amplify parameters (attack core)
            poisoned_update[key] = -extreme_value * global_model[key]  
        poisoned_updates.append(poisoned_update)
    return poisoned_updates