import unittest

from industry_agent_lab.data.customer_assets import (
    get_pipe_photo_path,
    load_logistics_order_rows,
    load_pipe_bom_rows,
    load_pipe_photo_observations,
    load_training_material_excerpt,
)
from industry_agent_lab.data.sft_dataset import load_candidate_sft_dataset


class TestCustomerAssets(unittest.TestCase):
    def test_load_customer_request_dataset(self) -> None:
        example_list = load_candidate_sft_dataset()

        self.assertGreaterEqual(len(example_list), 12)
        self.assertIn("pipe_labeling", {example.label for example in example_list})

    def test_load_three_customer_asset_groups(self) -> None:
        logistics_rows = load_logistics_order_rows()
        pipe_rows = load_pipe_bom_rows()
        pipe_observations = load_pipe_photo_observations()
        pipe_photo_path = get_pipe_photo_path()
        training_excerpt = load_training_material_excerpt()

        self.assertGreater(len(logistics_rows), 0)
        self.assertGreater(len(pipe_rows), 0)
        self.assertGreater(len(pipe_observations["observations"]), 0)
        self.assertTrue(pipe_photo_path.exists())
        self.assertIn("设备维护安全培训", training_excerpt)


if __name__ == "__main__":
    unittest.main()
