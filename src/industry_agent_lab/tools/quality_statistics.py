from dataclasses import dataclass

import numpy as np

from industry_agent_lab.data.quality_dataset import QualityDataset


@dataclass(frozen=True)
class FeatureSummary:
    """Numeric feature summary returned by the quality tool."""

    feature_name: str
    mean_value: float
    std_value: float
    min_value: float
    max_value: float


def summarize_features(
    quality_dataset: QualityDataset,
    feature_names: list[str],
) -> list[FeatureSummary]:
    """Summarize selected feature distributions.

    Args:
        quality_dataset: package-bundled quality proxy dataset
        feature_names: feature names requested by the agent

    Returns:
        feature summaries with basic statistics
    """
    if not feature_names:
        raise ValueError("feature_names must not be empty")

    summary_list: list[FeatureSummary] = []
    for feature_name in feature_names:
        if feature_name not in quality_dataset.feature_names:
            continue

        feature_index = quality_dataset.feature_names.index(feature_name)
        values = quality_dataset.values[:, feature_index]
        summary_list.append(
            FeatureSummary(
                feature_name=feature_name,
                mean_value=float(np.mean(values)),
                std_value=float(np.std(values)),
                min_value=float(np.min(values)),
                max_value=float(np.max(values)),
            )
        )

    return summary_list


def detect_requested_features(question: str, feature_names: list[str]) -> list[str]:
    """Detect dataset feature names mentioned in a question.

    Args:
        question: user question
        feature_names: allowed dataset feature names

    Returns:
        feature names that appear in the user question
    """
    normalized_question = question.lower().replace("_", " ")
    detected_features = [
        feature_name
        for feature_name in feature_names
        if feature_name.lower().replace("_", " ") in normalized_question
    ]

    if detected_features:
        return detected_features

    # POC fallback: expose two readable sensor-like columns for demo questions.
    return ["alcohol", "color_intensity"]
