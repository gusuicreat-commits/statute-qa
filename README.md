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
```

三条命令分别使用 jieba 分词的 BM25、Qwen3-Embedding-0.6B 向量检索，以及合并两路前 50 名的 RRF。首次运行向量检索需要取得模型权重并编码全库法条。索引和向量保存在 `data/cache/`，后续运行可以复用。`--limit 5` 只取集合的前 5 道题，检索范围仍是整个语料库。

调参使用 `tune`，它是从 1,235 道训练题中以种子 `20261208` 抽出的 200 题，按题号排序。参数确定后，把命令中的 `--split tune` 改成 `--split test`，即可在官方验证集的 308 题上做最终测试。用 `--split train` 可评测全部训练题。

官方题目文件每题占一行。校验时会移除 JSON 题目内部的换行后逐字比较，并核对两份标准答案的 ID 集合。结果文件保留问题原文。

终端显示各题平均的 Recall@10、Recall@50、MRR@10，以及从读取数据到完成计分的耗时。每次运行还会写入 `runs/<UTC时间>-<检索方式>-<集合>.json`，可按题号查看问题、标准答案、前 50 条法条的 ID 和得分，以及该题指标。

公开对照结果均为测试集 Recall@10。关键词检索为 **39.4%**，在训练集上微调的向量模型为 **60.6%**，Qwen3-Embedding-4B 为 **60.4%**。本项目默认向量模型的参数规模为 0.6B。
