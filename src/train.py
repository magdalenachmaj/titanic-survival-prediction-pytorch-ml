
import torch
import torch.nn as nn
from torch.optim import Adam

from src.model import TitanicNeuralNetwork


def initialize_training(input_size, learning_rate=0.001):
    """
    Initialize the neural network, loss function and optimizer.
    """

    model = TitanicNeuralNetwork(input_size)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate
    )

    return model, criterion, optimizer


def train_one_epoch(model, train_loader, criterion, optimizer):
    """
    Train the model for one epoch.
    """

    model.train()

    total_loss = 0.0

    for features, targets in train_loader:
        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * features.size(0)

    average_loss = total_loss / len(train_loader.dataset)

    return average_loss



def train_model(
    model,
    train_loader,
    criterion,
    optimizer,
    epochs=50
):
    """
    Train the neural network for multiple epochs.
    """

    history = {
        "train_loss": []
    }

    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        history["train_loss"].append(train_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"- Train Loss: {train_loss:.4f}"
            )

    return history
