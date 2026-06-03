from industry_agent_lab.agent.simple_agent import build_default_agent


def main() -> None:
    """Run a single local customer request demo."""
    agent = build_default_agent()
    question = "我现在有个物流单，你能不能帮我转化一下，最后给我一个中文 checklist？"
    answer = agent.answer_question(question)

    print("Question:")
    print(question)
    print("\nAnswer:")
    print(answer.response_text)
    print("\nTrace:")
    for trace_item in answer.trace:
        print(f"- {trace_item}")


if __name__ == "__main__":
    main()
