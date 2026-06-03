from dataclasses import dataclass


@dataclass(frozen=True)
class SftExample:
    """One supervised fine-tuning example for intent classification."""

    text: str
    label: str


def load_candidate_sft_dataset() -> list[SftExample]:
    """Load project-specific request examples.

    This is intentionally empty. Real customer projects may provide examples
    from chat logs, tickets, spreadsheets, images, PDFs, or training materials.

    Expected output:
        list[SftExample], where each item has text and label.
    """
    raise NotImplementedError(
        "No project dataset has been connected yet."
    )


def load_toy_sft_dataset() -> list[SftExample]:
    """Load a tiny built-in request classification dataset."""
    return [
        SftExample("我有一张物流单，帮我转成中文 checklist", "logistics_checklist"),
        SftExample("把提单里的收货人、件数、重量整理成核对清单", "logistics_checklist"),
        SftExample("发货通知里面缺哪些信息，帮我列一个中文检查表", "logistics_checklist"),
        SftExample("这些管子能不能按图纸标上编号", "pipe_labeling"),
        SftExample("根据 BOM 和安装图给管件匹配编号", "pipe_labeling"),
        SftExample("图纸里每根管对应哪个标签，帮我找出来", "pipe_labeling"),
        SftExample("我有员工培训教材，想做一个 AI 问答工具", "employee_training"),
        SftExample("把安全手册变成员工练习题和学习反馈", "employee_training"),
        SftExample("教材能不能自动出题并检查学习效果", "employee_training"),
        SftExample("今天上海天气怎么样", "fallback"),
        SftExample("帮我写一首诗", "fallback"),
        SftExample("打开一个无关的网站", "fallback"),
    ]
