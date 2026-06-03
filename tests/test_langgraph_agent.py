import unittest

from industry_agent_lab.agent.langgraph_agent import build_langgraph_agent


class TestLangGraphAgent(unittest.TestCase):
    def test_langgraph_agent_returns_answer_with_trace(self) -> None:
        app = build_langgraph_agent()

        result = app.invoke(
            {
                "question": "我想用 AI 培训员工，我手上有教材。",
                "intent": "",
                "answer": "",
                "trace": [],
            }
        )

        self.assertIn("资料来源：", result["answer"])
        self.assertIn("reflection=has_source", result["trace"])


if __name__ == "__main__":
    unittest.main()
