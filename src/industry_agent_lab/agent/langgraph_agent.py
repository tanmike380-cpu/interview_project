from typing import TypedDict

from langgraph.graph import END, StateGraph

from industry_agent_lab.agent.simple_agent import build_default_agent


class AgentState(TypedDict):
    """State passed between LangGraph nodes."""

    question: str
    intent: str
    answer: str
    trace: list[str]


def classify_intent(state: AgentState) -> AgentState:
    """Classify the question with a simple rule placeholder."""
    question = state["question"].lower()
    if any(word in question for word in ["quality", "batch", "statistics", "inspect"]):
        intent = "quality_analysis"
    elif any(word in question for word in ["rag", "source", "retrieve", "grounding"]):
        intent = "rag"
    else:
        intent = "fallback"

    return {
        **state,
        "intent": intent,
        "trace": state["trace"] + [f"classify_intent={intent}"],
    }


def run_industry_agent(state: AgentState) -> AgentState:
    """Call the existing simple agent as a LangGraph node."""
    agent = build_default_agent()
    agent_answer = agent.answer_question(state["question"])
    return {
        **state,
        "answer": agent_answer.response_text,
        "trace": state["trace"] + agent_answer.trace,
    }


def reflect_answer(state: AgentState) -> AgentState:
    """Add a minimal reflection marker.

    TODO: candidate can replace this with an LLM-based faithfulness check.
    """
    has_source = "Sources:" in state["answer"]
    reflection = "reflection=has_source" if has_source else "reflection=missing_source"
    return {
        **state,
        "trace": state["trace"] + [reflection],
    }


def build_langgraph_agent():
    """Build the minimal runnable LangGraph workflow."""
    graph = StateGraph(AgentState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("run_industry_agent", run_industry_agent)
    graph.add_node("reflect_answer", reflect_answer)

    graph.set_entry_point("classify_intent")
    graph.add_edge("classify_intent", "run_industry_agent")
    graph.add_edge("run_industry_agent", "reflect_answer")
    graph.add_edge("reflect_answer", END)
    return graph.compile()


def main() -> None:
    """Run a minimal LangGraph demo."""
    app = build_langgraph_agent()
    result = app.invoke(
        {
            "question": "Inspect a quality batch and cite the source.",
            "intent": "",
            "answer": "",
            "trace": [],
        }
    )
    print(result["answer"])
    print("trace:")
    for trace_item in result["trace"]:
        print(f"- {trace_item}")


if __name__ == "__main__":
    main()
