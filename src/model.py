
import torch
import torch.nn as nn


class TitanicNeuralNetwork(nn.Module):
    """
    Multilayer Perceptron for Titanic survival prediction.
    """

    def __init__(self, input_size):
        super(TitanicNeuralNetwork, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)
