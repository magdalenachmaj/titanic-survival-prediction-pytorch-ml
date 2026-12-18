
import torch
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


def evaluate_model(model, test_loader):
    """
    Evaluate the trained neural network on test data.
    """

    model.eval()

    all_targets = []
    all_probabilities = []

    with torch.no_grad():
        for features, targets in test_loader:
            logits = model(features)

            probabilities = torch.sigmoid(logits)

            all_targets.extend(targets.numpy().flatten())
            all_probabilities.extend(probabilities.numpy().flatten())

    y_true = np.array(all_targets)
    y_prob = np.array(all_probabilities)
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob)
    }

    cm = confusion_matrix(y_true, y_pred)

    return metrics, cm, y_true, y_pred
