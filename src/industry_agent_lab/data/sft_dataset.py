from dataclasses import dataclass


@dataclass(frozen=True)
class SftExample:
    """One supervised fine-tuning example for intent classification."""

    text: str
    label: str


def load_candidate_sft_dataset() -> list[SftExample]:
    """Load the candidate-provided SFT dataset.

    TODO: candidate task.
    Replace this placeholder with JSON/CSV/package-data loading logic.

    Expected output:
        list[SftExample], where each item has text and label.
    """
    raise NotImplementedError(
        "Please implement dataset loading from local JSON/CSV or package data."
    )


def load_toy_sft_dataset() -> list[SftExample]:
    """Load a tiny built-in dataset so the training pipeline can run."""
    return [
        SftExample("How do we evaluate RAG hallucination and source grounding?", "rag"),
        SftExample("Retrieve documents about answer citation and grounding.", "rag"),
        SftExample("Search the knowledge base for cockpit workflow guidance.", "rag"),
        SftExample("Call a tool to inspect alcohol statistics for this batch.", "tool_call"),
        SftExample("Use quality statistics to summarize sensor features.", "tool_call"),
        SftExample("Compare batch measurements with historical distribution.", "quality_analysis"),
        SftExample("Find outliers in manufacturing quality signals.", "quality_analysis"),
        SftExample("Analyze mean and standard deviation of color intensity.", "quality_analysis"),
        SftExample("Tell me a joke unrelated to the project.", "fallback"),
        SftExample("What is the weather today?", "fallback"),
        SftExample("Open a random website for me.", "fallback"),
    ]
