import unittest

from industry_agent_lab.agent.simple_agent import build_default_agent


class TestSimpleIndustryAgent(unittest.TestCase):
    def test_quality_question_calls_tool(self) -> None:
        agent = build_default_agent()
        answer = agent.answer_question("Inspect a quality batch using alcohol statistics")

        self.assertIn("quality_statistics", "\n".join(answer.trace))
        self.assertIn("alcohol", answer.response_text)

    def test_empty_question_raises_error(self) -> None:
        agent = build_default_agent()

        with self.assertRaises(ValueError):
            agent.answer_question("   ")


if __name__ == "__main__":
    unittest.main()
