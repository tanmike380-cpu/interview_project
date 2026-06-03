from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from industry_agent_lab.data.sft_dataset import SftExample


@dataclass(frozen=True)
class TinySftResult:
    """Training result for the lightweight SFT baseline."""

    accuracy: float
    report_text: str
    labels: list[str]


def build_tiny_sft_model() -> Pipeline:
    """Build the lightest runnable intent SFT baseline."""
    return Pipeline(
        steps=[
            ("vectorizer", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
            (
                "classifier",
                LogisticRegression(max_iter=200, class_weight="balanced"),
            ),
        ]
    )


def train_tiny_sft_model(example_list: list[SftExample]) -> tuple[Pipeline, TinySftResult]:
    """Train a tiny supervised intent classifier.

    Args:
        example_list: text-label examples

    Returns:
        trained sklearn pipeline and validation metrics
    """
    if len(example_list) < 6:
        raise ValueError("example_list must contain at least 6 examples")

    text_list = [example.text for example in example_list]
    label_list = [example.label for example in example_list]
    labels = sorted(set(label_list))

    train_texts, valid_texts, train_labels, valid_labels = train_test_split(
        text_list,
        label_list,
        test_size=0.3,
        random_state=42,
        stratify=label_list,
    )

    model = build_tiny_sft_model()
    model.fit(train_texts, train_labels)
    predicted_labels = model.predict(valid_texts)

    accuracy = float(accuracy_score(valid_labels, predicted_labels))
    report_text = classification_report(
        valid_labels,
        predicted_labels,
        labels=labels,
        zero_division=0,
    )
    return model, TinySftResult(
        accuracy=accuracy,
        report_text=report_text,
        labels=labels,
    )
