from dataclasses import dataclass


@dataclass(frozen=True)
class DomainNote:
    """Represent a short source document used by the local retrieval index."""

    source_id: str
    title: str
    text: str


def load_domain_notes() -> list[DomainNote]:
    """Load small client-project notes embedded with the project.

    Returns:
        Notes that simulate rough discovery materials from customer projects.
    """
    return [
        DomainNote(
            source_id="logistics_001",
            title="物流单转中文 checklist",
            text=(
                "客户希望把物流单、装箱单、提单或发货通知里的关键信息整理成中文检查清单。"
                "常见字段包括发货人、收货人、件数、重量、目的港、提货时间、危险品信息、"
                "随附文件和缺失项。输出应方便业务人员逐项核对。"
            ),
        ),
        DomainNote(
            source_id="pipe_001",
            title="管子按图纸编号",
            text=(
                "客户现场有多种规格的管子，需要根据图纸、BOM 或安装说明给管件匹配编号。"
                "图纸可能包含尺寸、材质、连接方式、位置关系和编号规则。结果需要支持人工复核，"
                "尤其要标出低置信度匹配和缺少图纸依据的编号。"
            ),
        ),
        DomainNote(
            source_id="training_001",
            title="教材转员工培训工具",
            text=(
                "客户希望把已有教材变成 AI 培训助手。系统应支持员工提问、章节知识问答、"
                "自动出题、错题反馈和学习记录。答案需要引用教材来源，避免编造教材中没有的内容。"
            ),
        ),
        DomainNote(
            source_id="delivery_001",
            title="客户原型交付要求",
            text=(
                "原型阶段不要求完整自动化，但需要明确输入、输出、人工确认点、失败情况和评测方法。"
                "建议保留处理轨迹，包括检索到的资料、调用过的工具、无法确认的字段和待人工复核项。"
            ),
        ),
        DomainNote(
            source_id="multimodal_001",
            title="多模态资料处理风险",
            text=(
                "如果输入包含图片、图纸、扫描 PDF 或现场照片，需要考虑 OCR、版面解析、"
                "视觉定位、尺度信息和人工复核。不能只输出自然语言结论，还要给出来源位置或证据。"
            ),
        ),
    ]
