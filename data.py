"""
Module containing model's dayta for the upcoming training.
"""
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from data_prep import load_and_prep_data 

class SteamDataset(Dataset):
    """
    Custom PyTorch Dataset for the Steam games data.
    
    Converts pandas DataFrames into PyTorch tensors suitable for neural network training.
    """
    def __init__(self, features, targets):
        """
        Initializes the dataset with features and target labels.
        
        :param features: pandas DataFrame containing the input features.
        :param targets: pandas Series containing the target labels (is_hit).
        """
        # Convert pandas/NumPy arrays to PyTorch float32 tensors
        self.X = torch.tensor(features.values, dtype=torch.float32)
        
        # unsqueeze(1) converts a 1D array of shape [batch_size] to a 2D array [batch_size, 1]
        # This shape is required by PyTorch loss functions like BCELoss
        self.y = torch.tensor(targets.values, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.X)

    def __getitem__(self, idx):
        """Retrieves a single sample (features and label) by its index."""
        return self.X[idx], self.y[idx]

def get_dataloaders(csv_path, batch_size=64):
    """
    Creates PyTorch DataLoaders for the training and testing sets.
    
    This factory function handles the entire data pipeline: loading, splitting,
    wrapping into Datasets, and creating iterative DataLoaders.
    
    param csv_path: Path to the raw Steam CSV file.
    param batch_size: Number of samples per batch (default is 64).
    return: A tuple containing (train_loader, test_loader, input_size).
    """
    # Get cleaned data from Pandas
    X, y = load_and_prep_data(csv_path)
    
    # Split into Train and Test sets (80% train, 20% test)
    # stratify=y ensures the same proportion of hits/flops in both sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Wrap into PyTorch Datasets
    train_dataset = SteamDataset(X_train, y_train)
    test_dataset = SteamDataset(X_test, y_test)
    
    # Create DataLoaders
    # Shuffle is True for training to prevent the model from memorizing the sequence
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Calculate the number of input features to dynamically define the model's input layer
    input_size = X_train.shape[1]
    
    # Return the loaders and the dynamic input size to the main script
    return train_loader, test_loader, input_size