from dataclasses import dataclass

from industry_agent_lab.data.domain_notes import load_domain_notes
from industry_agent_lab.data.quality_dataset import load_quality_dataset
from industry_agent_lab.retrieval.chunk_text import split_domain_notes
from industry_agent_lab.retrieval.tfidf_index import (
    SearchResult,
    TfidfIndex,
    build_tfidf_index,
    search_chunks,
)
from industry_agent_lab.tools.quality_statistics import (
    FeatureSummary,
    detect_requested_features,
    summarize_features,
)


@dataclass(frozen=True)
class AgentAnswer:
    """Final agent response plus a lightweight execution trace."""

    response_text: str
    trace: list[str]


@dataclass
class SimpleIndustryAgent:
    """Half-built agent that combines retrieval with one analysis tool."""

    retrieval_index: TfidfIndex
    quality_feature_names: list[str]
    quality_values: object
    source_top_k: int = 3

    def answer_question(self, question: str) -> AgentAnswer:
        """Answer a user question with retrieval and optional tool output.

        Args:
            question: user input

        Returns:
            answer text and execution trace
        """
        if not question.strip():
            raise ValueError("question must not be empty")

        search_result_list = search_chunks(self.retrieval_index, question, self.source_top_k)
        trace = [self._format_retrieval_trace(search_result_list)]

        feature_summary_list: list[FeatureSummary] = []
        if self._should_call_quality_tool(question):
            quality_dataset = load_quality_dataset()
            requested_features = detect_requested_features(question, quality_dataset.feature_names)
            feature_summary_list = summarize_features(quality_dataset, requested_features)
            trace.append(f"called quality_statistics with features={requested_features}")
        else:
            trace.append("skipped quality_statistics")

        response_text = self._compose_response(search_result_list, feature_summary_list)
        return AgentAnswer(response_text=response_text, trace=trace)

    def _should_call_quality_tool(self, question: str) -> bool:
        """Decide whether the quality statistics tool is needed."""
        trigger_words = ["quality", "batch", "feature", "statistics", "inspect", "outlier"]
        normalized_question = question.lower()
        return any(trigger_word in normalized_question for trigger_word in trigger_words)

    def _format_retrieval_trace(self, search_result_list: list[SearchResult]) -> str:
        """Format retrieved source ids for trace output."""
        source_ids = [result.source_id for result in search_result_list]
        return f"retrieved sources={source_ids}"

    def _compose_response(
        self,
        search_result_list: list[SearchResult],
        feature_summary_list: list[FeatureSummary],
    ) -> str:
        """Compose a concise grounded response from retrieved and tool outputs."""
        source_ids = ", ".join(result.source_id for result in search_result_list)
        top_result = search_result_list[0]

        response_parts = [
            "POC answer:",
            (
                "Use a retrieval-first workflow: decompose the request, retrieve "
                f"domain guidance, then cite sources. Most relevant note: {top_result.title}."
            ),
        ]

        if feature_summary_list:
            response_parts.append("Quality tool summary:")
            for summary in feature_summary_list:
                response_parts.append(
                    (
                        f"- {summary.feature_name}: mean={summary.mean_value:.2f}, "
                        f"std={summary.std_value:.2f}, min={summary.min_value:.2f}, "
                        f"max={summary.max_value:.2f}"
                    )
                )

        response_parts.append(f"Sources: {source_ids}")
        response_parts.append(
            "TODO: replace this template composer with an LLM and add faithfulness scoring."
        )
        return "\n".join(response_parts)


def build_default_agent() -> SimpleIndustryAgent:
    """Build the default local agent with embedded docs and sklearn data."""
    notes = load_domain_notes()
    chunk_list = split_domain_notes(notes)
    retrieval_index = build_tfidf_index(chunk_list)
    quality_dataset = load_quality_dataset()
    return SimpleIndustryAgent(
        retrieval_index=retrieval_index,
        quality_feature_names=quality_dataset.feature_names,
        quality_values=quality_dataset.values,
    )
