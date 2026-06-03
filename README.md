# 客户需求原型项目

我们最近收到几个客户的 AI 需求，想先做一个很小的原型，看看你怎么理解业务、拆解问题，并把它落成可以运行的代码。

这不是一个完整系统。仓库里只有一些半成品：简单的资料检索、很轻量的意图训练脚本、一个 LangGraph 流程骨架，以及少量测试。你可以基于它继续做，也可以重构，只要最后能说明你的方案为什么适合客户。

## 客户现在怎么提需求

客户不会说“我要 RAG、Agent、SFT”。他们通常会这样说：

1. “我现在有个物流单，你能不能帮我转化一下，最后给我一个中文 checklist？”
2. “我现在有各种各样的管子，你能不能按照图纸给每根管子标上对应编号？”
3. “我现在想用 AI 培训员工，我手上有教材，你能不能帮我做成一个能问答、能出题、能检查学习效果的工具？”

你需要把这些话翻译成可执行的 AI 方案。

## 我们希望看到什么

你不需要把所有功能做完。我们更想看你能不能：

- 判断每个需求需要哪些输入数据；
- 把客户需求拆成算法模块和工程模块；
- 写出一个能跑的最小版本；
- 说明哪些地方需要 RAG、OCR、多模态、Agent、工具调用或模型训练；
- 给出简单评测方法，而不是只展示 demo。

## 当前仓库里有什么

- 一个简单的客户需求识别器；
- 一些模拟项目资料，用于检索；
- `data/` 目录里的三类客户材料样例；
- 一个最轻量的训练脚本，用 TF-IDF + 线性分类器模拟 SFT；
- 一个 LangGraph 工作流骨架；
- 少量测试，保证主流程能跑。

## 怎么运行

安装依赖：

```bash
python3 -m pip install -r requirements.txt
```

运行客户需求 demo：

```bash
PYTHONPATH=src python3 demo.py
```

运行轻量训练脚本：

```bash
PYTHONPATH=src python3 scripts/train_tiny_sft.py
```

查看样例数据是否能加载：

```bash
PYTHONPATH=src python3 scripts/inspect_data_assets.py
```

运行 LangGraph demo：

```bash
PYTHONPATH=src python3 -m industry_agent_lab.agent.langgraph_agent
```

运行评测和测试：

```bash
PYTHONPATH=src python3 -m industry_agent_lab.evaluation.run_eval
PYTHONPATH=src python3 -m unittest discover -s tests
```

## 可以选择的推进方向

你可以任选一个客户需求深入做，也可以做一个统一入口：

- 物流单：从图片、PDF、Excel 或文本中抽取字段，输出中文 checklist，并标注缺失项；
- 管子编号：解析图纸、识别管件、匹配编号规则，输出标注结果和人工复核清单；
- 员工培训：解析教材，生成知识库问答、练习题、学习反馈和培训记录。

说明：`sklearn` 自带数据没有真实 PDF。当前仓库先用 CSV、TXT、JSON 代表客户材料；如果要做 PDF/OCR，可以在 `data/logistics/` 或 `data/employee_training/` 下继续补文件。

我们不要求你一次做完。重点是：先把客户话里的输入、输出、约束、风险和评测指标说清楚，再做一个能运行的小闭环。

## 提交时建议说明

请简短说明：

- 你选择了哪个客户需求；
- 你的最小可行方案是什么；
- 你用了哪些数据，哪些数据是假设的；
- 你如何验证结果是对的；
- 如果继续迭代，你下一步会做什么。
