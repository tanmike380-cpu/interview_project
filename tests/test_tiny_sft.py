import unittest

from industry_agent_lab.data.sft_dataset import load_toy_sft_dataset
from industry_agent_lab.training.tiny_sft_trainer import train_tiny_sft_model


class TestTinySftTrainer(unittest.TestCase):
    def test_train_tiny_sft_model_returns_metrics(self) -> None:
        _, result = train_tiny_sft_model(load_toy_sft_dataset())

        self.assertGreaterEqual(result.accuracy, 0.0)
        self.assertIn("employee_training", result.labels)


if __name__ == "__main__":
    unittest.main()
