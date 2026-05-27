from dataclasses import dataclass


@dataclass(frozen=True)
class DomainNote:
    """Represent a short source document used by the local RAG index."""

    source_id: str
    title: str
    text: str


def load_domain_notes() -> list[DomainNote]:
    """Load small industry notes embedded with the project.

    Returns:
        Domain notes that simulate automotive and manufacturing knowledge.
    """
    return [
        DomainNote(
            source_id="auto_agent_001",
            title="Intelligent cockpit agent workflow",
            text=(
                "An intelligent cockpit agent should decompose requests into "
                "intent recognition, safety checking, tool selection, action "
                "execution, and user confirmation. For risky actions, the "
                "agent should refuse or ask for confirmation before calling tools."
            ),
        ),
        DomainNote(
            source_id="mfg_quality_001",
            title="Manufacturing quality inspection",
            text=(
                "A quality inspection agent should compare batch features with "
                "historical distributions, identify outliers, and cite the "
                "measurements used for decisions. Numeric signals can be "
                "summarized by mean, standard deviation, minimum, and maximum."
            ),
        ),
        DomainNote(
            source_id="rag_eval_001",
            title="RAG evaluation checklist",
            text=(
                "RAG evaluation should track retrieval hit rate, answer grounding, "
                "hallucination rate, refusal behavior, and response latency. "
                "A useful answer should include source ids so reviewers can audit "
                "where the information came from."
            ),
        ),
        DomainNote(
            source_id="tool_call_001",
            title="Tool calling guideline",
            text=(
                "Tool calling works best when the planner extracts explicit "
                "arguments, validates allowed tool names, records tool outputs, "
                "and reflects on whether the output is enough to answer the user."
            ),
        ),
        DomainNote(
            source_id="unfinished_multimodal_001",
            title="Multimodal cockpit plan",
            text=(
                "A future multimodal cockpit demo can combine speech intent, OCR "
                "from dashboard images, and visual grounding. This repository only "
                "keeps the placeholder plan and does not implement image or audio "
                "models yet."
            ),
        ),
    ]
