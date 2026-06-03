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
    """Classify the customer request with a simple rule placeholder."""
    question = state["question"].lower()
    if any(word in question for word in ["物流", "提单", "发货", "收货", "checklist"]):
        intent = "logistics_checklist"
    elif any(word in question for word in ["管", "图纸", "bom", "编号", "标签"]):
        intent = "pipe_labeling"
    elif any(word in question for word in ["培训", "员工", "教材", "出题", "学习"]):
        intent = "employee_training"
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

    This only checks whether the draft carries sources. Real projects should
    add evidence checking, missing-field checks, and human-review routing.
    """
    has_source = "资料来源：" in state["answer"]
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
            "question": "我有一张物流单，想转成中文 checklist，方便同事核对。",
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
