import torch
import torch.nn as nn
import matplotlib.pyplot as plot
import random
import numpy as np

from model import SteamHitPredictor
from data import get_dataloaders

# ==========================================
# DEVICE CONFIGURATION (GPU/CPU)
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device used for calculations: {device}\n")

def set_seed(seed=42):
    """
    Fixes the random seed for complete reproducibility of results.
    
    Ensures that weight initialization and data shuffling yield the exact
    same results across different execution environments.
    
    param seed: Value for the random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True

set_seed(42)

# Load data and retrieve the dynamic input size
train_loader, test_loader, input_size = get_dataloaders('dataset/steam.csv', batch_size=64)

# Model initialization and transfer to the appropriate device
model = SteamHitPredictor(input_features=input_size).to(device)

# We keep reduction='none' to apply manual class weighting later in the training loop
criterion = nn.BCELoss(reduction='none')
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

NUM_EPOCHS = 100 

# === EARLY STOPPING VARIABLES ===
patience = 3                  # Number of epochs to wait for improvement
trigger_times = 0             # Counter for consecutive epochs without improvement
best_test_loss = float('inf') # Initialized to infinity
# ================================

train_losses = []
test_losses = []

print("Model training starts...\n")

for epoch in range(NUM_EPOCHS):
    # --- TRAINING PHASE ---
    model.train()
    running_train_loss = 0.0
    
    for batch_X, batch_y in train_loader:
        # Transfer batch data to GPU/CPU
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        outputs = model(batch_X)
        
        # 1. Calculate raw error (returns a vector of losses for the batch)
        raw_loss = criterion(outputs, batch_y)
        
        # 2. Apply class weights to handle dataset imbalance
        # Multiplies the loss by 4.3 if the true label is a Hit (1.0), otherwise by 1.0
        weights = torch.where(batch_y == 1.0, torch.tensor(4.3).to(device), torch.tensor(1.0).to(device))
        
        # 3. Multiply raw loss by weights and calculate the mean to get a scalar value
        loss = (raw_loss * weights).mean()
        
        # Backpropagation step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_train_loss += loss.item() * batch_X.size(0)
        
    epoch_train_loss = running_train_loss / len(train_loader.dataset)
    train_losses.append(epoch_train_loss)
    
    # --- VALIDATION PHASE ---
    model.eval()
    running_test_loss = 0.0
    
    with torch.no_grad(): # Disable gradient calculation for validation to save memory and compute
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            
            raw_loss = criterion(outputs, batch_y)
            
            # We also average the vector error during testing, but without the 4.3 weight bias
            # to see the true objective loss on the validation set
            loss = raw_loss.mean() 
            running_test_loss += loss.item() * batch_X.size(0)
            
    epoch_test_loss = running_test_loss / len(test_loader.dataset)
    test_losses.append(epoch_test_loss)
    
    print(f"Epoch: [{epoch+1:03d}/{NUM_EPOCHS}] -> Train Loss: {epoch_train_loss:.4f} | Test Loss: {epoch_test_loss:.4f}")

    # === EARLY STOPPING LOGIC ===
    if epoch_test_loss < best_test_loss:
        # Improvement found: save the model and reset the trigger
        best_test_loss = epoch_test_loss
        trigger_times = 0
        torch.save(model.state_dict(), "steam_hit_model_best.pth")
    else:
        # No improvement
        trigger_times += 1
        if trigger_times >= patience:
            print("Training is stopped.")
            break # Exit the training loop

print("\nResults are saved to 'steam_hit_model_best.pth'")

# ==========================================
# VISUALIZATION
# ==========================================

# Determine the actual number of epochs completed before early stopping
actual_epochs = len(train_losses)

plot.figure(figsize=(10, 5))

# Plot training and validation loss curves
plot.plot(range(1, actual_epochs + 1), train_losses, label='Train Loss', color='blue', marker='o')
plot.plot(range(1, actual_epochs + 1), test_losses, label='Test Loss', color='red', marker='x')

plot.title('Neural Network Training Dynamics (Loss Curve)')
plot.xlabel('Epoch')
plot.ylabel('BCE Loss Value')
plot.legend()
plot.grid(True)

plot.show()