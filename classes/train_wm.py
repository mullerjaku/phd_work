import os
import torch
import torch.nn as nn
import torch.optim as optim

from world_model_class import WorldModel 

def load_training_data(filename):
    data = []
    with open(filename, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 0:
                continue
            data.append([float(x) for x in parts])

    data = torch.tensor(data, dtype=torch.float32)
    

    states = data[:, 0:2]
    actions = data[:, 8:10]
    next_states = data[:, 11:13]

    return states, actions, next_states

# --- Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
state_dim = 2
action_dim = 2

# Model
# in_dim = state + action (2+2=4), out_dim = state (2)
model = WorldModel(in_dim=state_dim + action_dim, hidden_dim=256, out_dim=state_dim).to(device)
criterion = nn.GaussianNLLLoss(full=True)

optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
metric_mae = nn.L1Loss(reduction="none")

model.train()

# Load data
states, actions, next_states = load_training_data("train.txt")
val_states, val_actions, val_next_states = load_training_data("val.txt")

# Move to device
states = states.to(device)
actions = actions.to(device)
next_states = next_states.to(device)
val_states = val_states.to(device)
val_actions = val_actions.to(device)
val_next_states = val_next_states.to(device)

epochs = 500
batch_size = 64
dataset_size = states.shape[0]

best_metric = float("inf")
best_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model_wm", "world_model.pth")
os.makedirs(os.path.dirname(best_model_path), exist_ok=True)

print(f"Training on device: {device}")

for epoch in range(epochs):
    model.train()  # make sure the model is in train mode
    perm = torch.randperm(dataset_size, device=device)
    
    total_loss = 0

    for i in range(0, dataset_size, batch_size):
        idx = perm[i:i + batch_size]

        s = states[idx]
        a = actions[idx]
        ns = next_states[idx]

        mu, var = model(s, a)
        target_delta = ns - s
        loss = criterion(mu, target_delta, var)
        loss = loss + 1e-4 * (mu.pow(2).mean() + var.pow(2).mean())
        optimizer.zero_grad()
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        total_loss += loss.item()

    # --- Validation ---
    if epoch % 20 == 0:
        model.eval()
        with torch.no_grad():
            # Distribution parameters for the validation set
            val_mu, val_logvar = model(val_states, val_actions)
            
            # Reconstruct the absolute state for the metric
            # Predicted state = previous state + mean change (mu)
            val_pred_abs = val_states + val_mu
            
            # MAE between the reconstructed prediction and the real next state
            per_dim_error = torch.mean(torch.abs(val_pred_abs - val_next_states), dim=0)
            
            # Model-selection metric (sum of errors over all dimensions)
            val_metric = per_dim_error.sum().item()
            
            # Mean loss per epoch
            avg_train_loss = total_loss / (dataset_size / batch_size)

        print(f"\nEpoch {epoch}")
        print(f"Train NLL Loss: {avg_train_loss:.6f}")
        print(f"Val metric (sum MAE): {val_metric:.6f}")
        print(f"Per-dim MAE: {per_dim_error.tolist()}")
        
        # Model uncertainty (optional)
        avg_std = torch.exp(0.5 * val_logvar).mean().item()
        print(f"Avg Model Uncertainty (std): {avg_std:.6f}\n")

        if val_metric < best_metric:
            best_metric = val_metric

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_mae_per_dim": per_dim_error.cpu().numpy().tolist(),
                    "val_metric": best_metric,
                    "epoch": epoch
                },
                best_model_path
            )

            print(f"--> New best model saved. Metric = {best_metric:.6f}")

print("\nTraining finished.")
print(f"Best model saved to:\n{best_model_path}")

import torch


os.makedirs(os.path.dirname(best_model_path), exist_ok=True)


