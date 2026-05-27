from dataclasses import dataclass

from industry_agent_lab.agent.simple_agent import build_default_agent
from industry_agent_lab.retrieval.tfidf_index import search_chunks


@dataclass(frozen=True)
class EvalCase:
    """One small evaluation case for the POC."""

    question: str
    expected_source_id: str
    should_call_quality_tool: bool


def load_eval_cases() -> list[EvalCase]:
    """Load a tiny hand-written evaluation set."""
    return [
        EvalCase(
            question="How do we evaluate hallucination and source grounding in RAG?",
            expected_source_id="rag_eval_001",
            should_call_quality_tool=False,
        ),
        EvalCase(
            question="Inspect a quality batch using alcohol statistics",
            expected_source_id="mfg_quality_001",
            should_call_quality_tool=True,
        ),
        EvalCase(
            question="When should a cockpit agent ask for confirmation before tool use?",
            expected_source_id="auto_agent_001",
            should_call_quality_tool=False,
        ),
    ]


def calculate_eval_metrics() -> dict[str, float]:
    """Calculate retrieval and routing metrics for the local POC."""
    agent = build_default_agent()
    eval_cases = load_eval_cases()

    retrieval_hits = 0
    routing_hits = 0
    for eval_case in eval_cases:
        search_result_list = search_chunks(agent.retrieval_index, eval_case.question, top_k=1)
        if search_result_list[0].source_id == eval_case.expected_source_id:
            retrieval_hits += 1

        did_call_quality_tool = agent._should_call_quality_tool(eval_case.question)
        if did_call_quality_tool == eval_case.should_call_quality_tool:
            routing_hits += 1

    total_count = len(eval_cases)
    return {
        "retrieval_hit_rate": retrieval_hits / total_count,
        "tool_routing_accuracy": routing_hits / total_count,
        "case_count": float(total_count),
    }


def main() -> None:
    """Print local evaluation metrics."""
    metrics = calculate_eval_metrics()
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.3f}")


if __name__ == "__main__":
    main()
