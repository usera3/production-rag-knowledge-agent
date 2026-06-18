# FAQ

## Does this project train a large language model?

No. This project does not train a large language model. It focuses on retrieval, indexing, answer grounding, and evaluation.

## How does refusal work?

The agent calculates retrieval confidence from ranked chunks. If the confidence is below the configured threshold, it refuses to answer and returns cited evidence when available.

## 中文说明

这个项目不会训练大模型，也不会微调大模型。它重点展示检索、索引、引用式回答、拒答策略和离线评测。

拒答逻辑基于检索置信度。当相关证据不足时，系统会返回 `refused: true`，避免编造没有来源的回答。
