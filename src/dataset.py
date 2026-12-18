
import torch
from torch.utils.data import Dataset


class TitanicDataset(Dataset):
    """
    PyTorch Dataset for Titanic survival prediction.
    """

    def __init__(self, features, targets):
        self.features = torch.tensor(
            features.toarray() if hasattr(features, "toarray") else features,
            dtype=torch.float32
        )

        self.targets = torch.tensor(
            targets.to_numpy() if hasattr(targets, "to_numpy") else targets,
            dtype=torch.float32
        ).reshape(-1, 1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]
