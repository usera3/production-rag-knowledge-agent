# Security and Guardrails

The agent avoids unsupported claims by using confidence-based refusal.

The answer endpoint returns:

- `answer`
- `confidence`
- `citations`
- `matched_terms`
- `refused`

In prose, the answer endpoint returns `answer`, `confidence`, `citations`, `matched_terms`, and `refused`.

The system does not execute shell commands from user questions. It only searches the indexed document chunks.

## 中文说明

安全边界主要体现在三点：

1. 低置信度拒答，避免编造没有来源的回答。
2. 答案返回引用来源，方便人工核验，帮助用户确认回答是否来自可信文档来源。
3. 当前版本不会执行用户问题里的 Shell 命令，只会检索已索引文档。

回答接口会返回 `answer`、`confidence`、`citations`、`matched_terms` 和 `refused` 字段。
