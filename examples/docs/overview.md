# Production RAG Knowledge Agent

This project provides a local-first knowledge assistant.

It supports:

- Markdown, TXT, and PDF ingestion
- Chunking with overlap
- Hybrid retrieval with BM25 and TF-IDF
- Cited answers
- Refusal for low-confidence questions
- Offline evaluation
- Optional FastAPI service

The design goal is to be measurable and easy to demo.

## 中文说明

这个项目是一个本地优先的个人知识库助手，目标是可评测、可复现、容易演示。

它支持 Markdown、TXT 和 PDF 文档导入，支持带重叠窗口的文档分块，支持离线评测，使用 BM25 与 TF-IDF 做混合检索，并返回带引用来源的答案。

当问题缺乏足够依据时，系统会触发低置信度拒答，而不是编造没有来源的结论。
