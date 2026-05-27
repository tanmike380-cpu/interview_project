from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_wine


@dataclass(frozen=True)
class QualityDataset:
    """Container for package-bundled quality proxy data."""

    feature_names: list[str]
    values: np.ndarray
    target_names: list[str]


def load_quality_dataset() -> QualityDataset:
    """Load sklearn wine data as a manufacturing-quality proxy dataset.

    Returns:
        A numeric dataset with feature names and class labels.
    """
    dataset = load_wine()
    return QualityDataset(
        feature_names=list(dataset.feature_names),
        values=dataset.data,
        target_names=list(dataset.target_names),
    )
