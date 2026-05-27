# 大模型算法实习生半成品项目

这是一个面向“大模型算法实习生”岗位的候选人作业项目。项目不是完整产品，而是一个刻意只完成一半的工程骨架，用来观察候选人是否能把数据加载、轻量 SFT、Agent 编排和基础评测串起来。

## 这个项目是什么

项目模拟一个行业智能问答/Agent 场景：

- 有一批行业知识片段，用来做简单 RAG 检索；
- 有一个轻量训练脚本，用来做意图分类 SFT；
- 有一个 LangGraph 工作流骨架，用来演示“检索 -> 工具判断 -> 回答生成”；
- 有基础测试和评测脚本，用来检查候选人的改动是否能跑通。

当前版本为了避免下载大模型和外部数据，训练部分先用 `sklearn` 的 TF-IDF + 线性分类器模拟最小 SFT 流程。候选人可以把它替换成 DistilBERT、TinyBERT 或其他轻量 Transformer。

## 候选人要做什么

请候选人完成下面几件事：

1. 补全数据集加载逻辑
   - 文件位置：`src/industry_agent_lab/data/sft_dataset.py`
   - 当前 `load_candidate_sft_dataset()` 里面是空实现；
   - 候选人需要从本地 JSON/CSV，或 Python 包自带数据中加载训练样本；
   - 输出格式需要包含 `text` 和 `label` 两列。

2. 跑通轻量 SFT 训练
   - 入口脚本：`scripts/train_tiny_sft.py`
   - 当前默认会跑一个内置 toy dataset；
   - 候选人需要改成优先使用自己加载的数据；
   - 训练目标是把用户问题分类到 `rag`、`tool_call`、`quality_analysis`、`fallback` 等意图。

3. 完善 LangGraph Agent
   - 文件位置：`src/industry_agent_lab/agent/langgraph_agent.py`
   - 当前只实现了最小可运行流程；
   - 候选人需要补充更合理的节点，例如意图识别、工具参数抽取、结果反思、拒识判断；
   - 可以接入真实 LLM，也可以先用规则或训练好的分类器代替。

4. 补充评测
   - 文件位置：`src/industry_agent_lab/evaluation/run_eval.py`
   - 当前只评测了检索命中率和工具路由准确率；
   - 候选人可以增加意图分类准确率、答案是否带来源、拒识率等指标。

## 怎么运行

安装依赖：

```bash
python3 -m pip install -r requirements.txt
```

运行普通 Agent demo：

```bash
PYTHONPATH=src python3 demo.py
```

运行轻量 SFT 训练：

```bash
PYTHONPATH=src python3 scripts/train_tiny_sft.py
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

## 已经完成的部分

- 行业知识片段和 TF-IDF 检索；
- 简单 Agent 问答和工具调用；
- 轻量 SFT 训练脚本；
- 最小 LangGraph 工作流；
- 基础评测和单元测试。

## 故意留空的部分

- 真实数据集加载；
- BERT/TinyBERT/DistilBERT 微调；
- LangGraph 的复杂任务规划；
- 工具参数抽取和结果反思；
- 更完整的评测集和分析报告。

## 面试观察点

可以重点看候选人是否能：

- 读懂半成品代码并快速定位 TODO；
- 把数据处理成稳定的训练格式；
- 跑通一个最小训练流程，而不是只写伪代码；
- 理解 Agent 节点拆分、状态传递和工具调用；
- 用测试或评测指标说明自己的改动有效。
