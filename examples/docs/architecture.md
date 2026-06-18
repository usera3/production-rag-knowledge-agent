# Architecture

The system is split into four parts:

1. document ingestion
2. chunking and indexing
3. search and answer synthesis
4. evaluation and API serving

The index stores chunk metadata, the source path, and the text used for retrieval.

## 中文说明

系统拆成四个部分：文档导入、分块与索引、检索与答案生成、评测与 API 服务。

索引会保存 chunk 元数据、来源路径和用于检索的文本。检索阶段会组合 BM25 关键词分数与 TF-IDF 向量相似度，然后把最相关的片段作为引用返回。
