"""
Module containing model's architecture for the Steam Hit Predictor.
"""
import torch.nn as nn

class SteamHitPredictor(nn.Module):
    """
    A Multi-Layer Perceptron (MLP) neural network for binary classification.
    Predicts whether a Steam game will be a "hit" based on numerical and categorical features.
    """
    def __init__(self, input_features):
        """
        Initializes the network layers.

        :param input_features: The number of input features (dynamically calculated from the dataset).
        """
        super(SteamHitPredictor, self).__init__()
        
        # First hidden layer: Input -> 64 neurons
        self.layer1 = nn.Linear(input_features, 64)
        self.relu1 = nn.ReLU()
        
        # Second hidden layer: 64 -> 32 neurons
        self.layer2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        
        # Output layer: 32 -> 1 neuron (probability of being a hit)
        self.output_layer = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        Defines the forward pass of the neural network.

        param x: Input tensor containing batch features.
        return: Output tensor containing prediction probabilities (0.0 to 1.0).
        """
        x = self.relu1(self.layer1(x))
        x = self.relu2(self.layer2(x))
        x = self.sigmoid(self.output_layer(x))
        return x