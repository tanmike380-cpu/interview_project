from industry_agent_lab.agent.simple_agent import build_default_agent


def main() -> None:
    """Run a single local demo question."""
    agent = build_default_agent()
    question = "How should an agent inspect alcohol and color intensity for a quality batch?"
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
