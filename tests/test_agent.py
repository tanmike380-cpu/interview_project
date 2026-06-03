import unittest

from industry_agent_lab.agent.simple_agent import build_default_agent


class TestSimpleIndustryAgent(unittest.TestCase):
    def test_logistics_request_returns_checklist_draft(self) -> None:
        agent = build_default_agent()
        answer = agent.answer_question("我有一张物流单，帮我转成中文 checklist")

        self.assertIn("logistics_checklist", "\n".join(answer.trace))
        self.assertIn("中文核对清单", answer.response_text)

    def test_empty_question_raises_error(self) -> None:
        agent = build_default_agent()

        with self.assertRaises(ValueError):
            agent.answer_question("   ")


if __name__ == "__main__":
    unittest.main()
