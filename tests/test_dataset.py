
import numpy as np
from src.dataset import TitanicDataset


def test_dataset_length():
    X = np.random.rand(10, 5)
    y = np.random.randint(0, 2, 10)

    dataset = TitanicDataset(X, y)

    assert len(dataset) == 10


def test_dataset_item_shapes_and_types():
    X = np.random.rand(10, 5)
    y = np.random.randint(0, 2, 10)

    dataset = TitanicDataset(X, y)
    features, label = dataset[0]

    assert features.shape == (5,)
    assert label.shape == (1,)
    assert features.dtype.name == "float32" if hasattr(features.dtype, "name") else str(features.dtype) == "torch.float32"
    assert str(label.dtype) == "torch.float32"
