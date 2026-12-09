# 中文法条检索与带出处问答

普通人用大白话问法律问题，系统从 5.5 万条法条里找出相关条文，生成带出处的回答，并用代码核对引用；依据不足时不答或说明还缺什么。每一步都用公开数据集里法律团队标注的标准答案打分。

数据：[STARD](https://github.com/oneal2000/STARD)、[LeCoQA](https://github.com/oneal2000/LeCoQA)（MIT 协议）。法条是论文发布时的版本快照，部分法律已修订，评测按快照计算，不能当现行法律使用。

本项目只做法条定位和资料参考，不替代律师意见。

## 怎么跑评测

在仓库根目录执行 `uv sync --extra local` 安装依赖。将 STARD 的 `corpus.jsonl`、`queries.json`、`stard_dev.query.txt` 和 `stard_qrels.dev.tsv` 放在 `data/raw/`，也可以用 `--data-dir` 指定它们所在的目录。

```bash
uv run python -m statute_qa.evaluate --retriever bm25 --split tune
uv run python -m statute_qa.evaluate --retriever dense --split tune
uv run python -m statute_qa.evaluate --retriever hybrid --split tune
uv run python -m statute_qa.evaluate --retriever hybrid --bm25-weight 0.3 --split tune
uv run python -m statute_qa.evaluate --retriever rerank --model 0.6b --reranker 0.6b --rerank-instruction legal --split tune
```

`bm25` 用 jieba 分词做关键词检索，`dense` 用 Qwen3-Embedding 做向量检索。`hybrid` 取两路各自的前 50 名，用 RRF 合并。两路权重默认都是 1。仅 `hybrid` 支持 `--bm25-weight`，取值须为有限正数。例如设为 0.3 时，BM25 一路的贡献乘以 0.3，向量权重仍为 1。

`rerank` 取 BM25 和向量检索各自前 50 条法条的并集，每题最多 100 条候选。Qwen3-Reranker 给每个「问题、法条」对打分，按分数取前 50 条。仅 `rerank` 支持 `--reranker 0.6b|4b`（默认 `0.6b`）和 `--rerank-instruction legal|generic`（默认中文法律说明 `legal`，`generic` 为模型的通用英文说明）。重排时每题的整组候选按法条 id 排序后一次打分，分数按题缓存在 `data/cache/`；语料、重排模型版本、重排说明和候选集合都相同时直接复用，任何一项变了就整组重算，保证同一题的分数来自同一次计算。

`dense`、`hybrid` 和 `rerank` 的向量检索默认用 0.6B 模型和中文法律任务说明。`--model 4b` 换成 Qwen3-Embedding-4B，`--instruction generic` 换成通用英文说明，`--instruction none` 不加说明。设备由 sentence-transformers 自动选择（NVIDIA 显卡需要装能识别 CUDA 的 PyTorch），精度按模型自带配置，写在结果文件的 `precision` 里。首次运行需要取得向量模型权重并编码全库法条。索引、法条向量和问题向量保存在 `data/cache/`，所需向量全部命中缓存时跳过向量模型权重加载。`--gpu-memory 5.5` 给每个模型分配最多 5.5 GiB 显存用于放置模型层，其余层放在内存里。重排时这个参数同时传给向量模型和重排模型。`--limit 5` 只取集合的前 5 道题，检索范围仍是整个语料库。

调参使用 `tune`，它是从 1,235 道训练题中以种子 `20261208` 抽出的 200 题，按题号排序。参数确定后，把命令中的 `--split tune` 改成 `--split test`，即可在官方验证集的 308 题上做最终测试。用 `--split train` 可评测全部训练题。

官方题目文件每题占一行。校验时会移除 JSON 题目内部的换行后逐字比较，并核对两份标准答案的 ID 集合。结果文件保留问题原文。

终端显示各题平均的 Recall@10、Recall@50、MRR@10，以及从读取数据到完成计分的耗时。每次运行还会写入 `runs/<UTC时间>-<检索方式>-<集合>.json`，可按题号查看问题、标准答案、前 50 条法条的 ID 和得分，以及该题指标。

公开对照结果均为测试集 Recall@10。关键词检索为 **39.4%**，在训练集上微调的向量模型为 **60.6%**，Qwen3-Embedding-4B 为 **60.4%**。本项目默认向量模型的参数规模为 0.6B。

## 当前结果（阶段 1）

在 STARD 官方验证集的 308 题上做最终测试（`--split test`），单次运行：

| 检索方式 | Recall@10 | Recall@50 | MRR@10 |
| --- | ---: | ---: | ---: |
| BM25（jieba 分词） | 40.41% | 56.30% | 0.3365 |
| Qwen3-Embedding-0.6B 向量检索 | 62.75% | 81.00% | 0.5418 |
| 两路 RRF 融合（BM25 + 0.6B） | 57.86% | 77.90% | 0.4666 |
| Qwen3-Embedding-4B 向量检索 | 72.49% | 88.01% | 0.6075 |

- BM25 的 Recall@10 为 40.41%，与论文报告的 39.4% 接近。
- 在同一台 RTX 5070 上、同样用中文法律说明和 bfloat16 精度，4B 比 0.6B 的 Recall@10 高 9.69 个百分点（72.49% 对 62.80%）。
- 公开的 4B 结果（[seek-far/stard_lab](https://github.com/seek-far/stard_lab) 的一阶段检索，同一份 308 题）为 60.36%，没有写明问题前加了什么任务说明。本项目的 4B 换成通用英文说明后为 67.97%，仍高于该结果，说明两边还有别的设置不同（例如法条文本的拼法或截断长度），目前没能复现它。
- 任务说明对本项目的 0.6B 模型影响明显：在调参集 200 题上，用本项目的中文法律说明 Recall@10 为 63.88%，换成 Qwen 官方的通用英文说明 `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ` 为 58.23%，不加说明为 56.90%。在 `--retriever dense --split tune` 后面分别加 `--instruction legal`、`--instruction generic`、`--instruction none` 复现。4B 在同一调参集上依次为 66.38%、65.20%、60.92%：不加说明都明显吃亏，但通用说明和中文法律说明的差距从 0.6B 的 5.65 个百分点缩小到 1.18 个百分点。
- 4B 在调参集（66.38%）和测试集（72.49%）上差了 6 个百分点，0.6B 两边差约 1 个百分点。调参集只有 200 题，单题波动大，比较不同设置时以同一集合内的差距为准。
- 等权 RRF 融合在这次测试中让 Recall@10 比单用向量检索下降 4.89 个百分点（40 题下降、20 题上升），原因留到阶段 2 逐题分析。
- 同一套代码换机器结果基本不变：0.6B 在 RTX 5070 笔记本显卡上测试集 Recall@10 为 62.80%（Apple M4 上 62.75%），308 题中 306 题的单题 Recall@10 相同，差别来自不同硬件上浮点计算的细微差异。
- 在 Apple M4 上，首次运行（调参集 200 题，含编码全库 55,348 条法条并写入缓存）整次评测约 53 分钟；复用法条向量缓存后，测试集 308 题整次评测约 14 秒。在 RTX 5070 笔记本显卡（8 GB 显存）上，0.6B 编码全库并跑完测试集整次约 6 分钟；4B 装不下整张显卡，用 `--gpu-memory 5.5` 把一部分层放在内存里，编码全库约 3 小时 55 分钟。以上都含数据读取、模型加载和计分。
