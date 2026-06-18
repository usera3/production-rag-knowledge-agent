# Evaluation

The benchmark report includes:

- `recall_at_k`
- `answer_term_hit_rate`
- `refusal_rate`

`recall_at_k` checks whether expected sources appear in the retrieved citations.

`answer_term_hit_rate`（答案关键词命中率）用于做回归测试，checks whether expected answer terms appear in the generated answer.

`refusal_rate` reports how often the agent refuses to answer.

## 中文说明

评测报告包括三个评测指标：召回率、答案关键词命中率和拒答率。

评测脚本会输出召回率、答案关键词命中率和拒答率。

召回率用于检查预期来源是否出现在引用中。

答案关键词命中率用于做回归测试，确认答案没有偏离关键事实。

拒答率用于观察系统是否会在证据不足时停止回答。
