from dataclasses import dataclass

from industry_agent_lab.data.domain_notes import load_domain_notes
from industry_agent_lab.retrieval.chunk_text import split_domain_notes
from industry_agent_lab.retrieval.tfidf_index import (
    SearchResult,
    TfidfIndex,
    build_tfidf_index,
    search_chunks,
)


@dataclass(frozen=True)
class AgentAnswer:
    """Final agent response plus a lightweight execution trace."""

    response_text: str
    trace: list[str]


@dataclass
class SimpleIndustryAgent:
    """Half-built agent that turns customer requests into delivery drafts."""

    retrieval_index: TfidfIndex
    source_top_k: int = 3

    def answer_question(self, question: str) -> AgentAnswer:
        """Draft a response for a raw customer request.

        Args:
            question: raw customer request

        Returns:
            answer text and execution trace
        """
        if not question.strip():
            raise ValueError("question must not be empty")

        search_result_list = search_chunks(self.retrieval_index, question, self.source_top_k)
        trace = [self._format_retrieval_trace(search_result_list)]
        request_type = self.classify_request_type(question)
        trace.append(f"classified request_type={request_type}")

        response_text = self._compose_response(question, request_type, search_result_list)
        return AgentAnswer(response_text=response_text, trace=trace)

    def classify_request_type(self, question: str) -> str:
        """Classify the customer request into a broad project type."""
        normalized_question = question.lower()
        if any(word in normalized_question for word in ["物流", "提单", "发货", "收货", "checklist"]):
            return "logistics_checklist"
        if any(word in normalized_question for word in ["管", "图纸", "bom", "编号", "标签"]):
            return "pipe_labeling"
        if any(word in normalized_question for word in ["培训", "员工", "教材", "出题", "学习"]):
            return "employee_training"
        return "unknown"

    def _format_retrieval_trace(self, search_result_list: list[SearchResult]) -> str:
        """Format retrieved source ids for trace output."""
        source_ids = [result.source_id for result in search_result_list]
        return f"retrieved sources={source_ids}"

    def _compose_response(
        self,
        question: str,
        request_type: str,
        search_result_list: list[SearchResult],
    ) -> str:
        """Compose a rough delivery draft from retrieved materials."""
        source_ids = ", ".join(result.source_id for result in search_result_list)
        top_result = search_result_list[0]
        delivery_hint_map = {
            "logistics_checklist": (
                "建议先抽取物流单字段，再生成中文核对清单，并把缺失字段单独列出。"
                "最小版本可以从纯文本或 CSV 开始，后续再接 OCR/PDF 解析。"
            ),
            "pipe_labeling": (
                "建议先定义图纸、BOM、现场照片三类输入，再输出编号匹配表和低置信度复核项。"
                "最小版本可以只处理结构化 BOM，后续再接图纸识别。"
            ),
            "employee_training": (
                "建议先把教材切分成知识片段，支持问答、出题和错题反馈。"
                "最小版本可以先做文本教材 RAG，后续补学习记录和评测。"
            ),
            "unknown": (
                "当前需求类型不够明确，建议先追问输入材料、目标输出、验收标准和人工复核方式。"
            ),
        }

        response_parts = [
            "客户需求初步理解：",
            f"- 原始需求：{question}",
            f"- 初步类型：{request_type}",
            f"- 参考资料：{top_result.title}",
            "",
            "可交付的最小版本：",
            f"- {delivery_hint_map[request_type]}",
            "- 输出需要带来源、待确认项和人工复核入口。",
            "",
            "建议补充确认：",
            "- 输入材料格式是什么？图片、PDF、Excel、文本还是混合？",
            "- 输出给谁使用？业务人员、现场工人、培训管理员还是员工本人？",
            "- 错误成本在哪里？漏字段、错编号、答错教材内容分别如何处理？",
        ]

        response_parts.append("")
        response_parts.append(f"资料来源：{source_ids}")
        return "\n".join(response_parts)


def build_default_agent() -> SimpleIndustryAgent:
    """Build the default local agent with embedded customer discovery notes."""
    notes = load_domain_notes()
    chunk_list = split_domain_notes(notes)
    retrieval_index = build_tfidf_index(chunk_list)
    return SimpleIndustryAgent(retrieval_index=retrieval_index)
