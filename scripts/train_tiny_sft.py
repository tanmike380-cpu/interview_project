from industry_agent_lab.data.sft_dataset import (
    load_candidate_sft_dataset,
    load_toy_sft_dataset,
)
from industry_agent_lab.training.tiny_sft_trainer import train_tiny_sft_model


def load_training_examples():
    """Load candidate data first, then fall back to the toy dataset."""
    try:
        return load_candidate_sft_dataset()
    except NotImplementedError:
        print("No project dataset is connected. Falling back to toy request examples.")
        return load_toy_sft_dataset()


def main() -> None:
    """Run the tiny SFT training flow."""
    example_list = load_training_examples()
    model, result = train_tiny_sft_model(example_list)

    print("labels:", ", ".join(result.labels))
    print(f"validation_accuracy: {result.accuracy:.3f}")
    print(result.report_text)
    print("sample_prediction:", model.predict(["把教材做成员工培训问答"])[0])


if __name__ == "__main__":
    main()
