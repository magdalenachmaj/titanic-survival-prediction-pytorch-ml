
import torch
from src.model import TitanicNeuralNetwork


def test_model_output_shape():
    model = TitanicNeuralNetwork(input_size=10)

    X = torch.randn(4, 10)
    output = model(X)

    assert output.shape == (4, 1)


def test_model_outputs_finite_values():
    model = TitanicNeuralNetwork(input_size=10)

    X = torch.randn(4, 10)
    output = model(X)

    assert torch.isfinite(output).all()
