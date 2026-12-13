# W6 · LLM API 工程化：一个脚本 + 一份 JSONL 日志

> 对应周报「计划 1」。目标不是把样例代码跑通，而是把老师清单上的七条逐个落到自己的代码里。

## 做了什么

一个命令行脚本 `llm_summarize.py`：读本地文本 → 组 messages → 调 OpenAI 兼容接口 → 每次尝试写一行 JSONL。另配一个本地兼容端点 `mock_endpoint.py`（只实现 `/v1/chat/completions`，支持 SSE 分块、`usage`、429 限流），用于在没有真实密钥时把链路跑通。

代码位置：`遥感AI入门/W6-20261213/01-llm-api/`（脚本不进本仓库，这里只留笔记与数据）。

## 七条落在哪

| 清单条目 | 做法 |
|---|---|
| key 进环境变量 | `LLM_API_KEY` 只从 `os.environ` 读；日志只写 `sha256` 前 8 位指纹 + 来源标记 |
| system/user/assistant | system 放规则，user 放正文，assistant 放历史轮次输出 |
| temperature / max_tokens / stream | 三个都是命令行参数，逐次写进日志 `params` |
| 多轮上下文 | `--turns N` 把上一轮输出作为 assistant 消息带回，日志里 `roles` 可核对 |
| JSON 结构化输出 | system 里下约束，返回后 `json.loads` 校验并记 `json_valid` |
| 超时/限流/重试/日志 | `--timeout`；429 与 5xx 按 `2^attempt` 秒退避；每次尝试一行 |
| 厂商差异 | base_url 与模型名做成表（deepseek / dashscope / openai / local），可被参数或环境变量覆盖 |

## 实测

| 观察 | 数据 |
|---|---|
| 限流重试 | 首次 429，退避 2.0 秒后成功；日志 1 行 `http_error` + 1 行 `ok`，`attempt` 1→2 |
| temperature=0 | 同输入两次，输出逐字节相同（`diff` 无差异） |
| temperature=1 | 同输入两次，method 从「迭代消息传递」变成「旋转框检测 + 关系推理」，completion 38→42 |
| token | prompt 恒 167；completion 38–42；total 205–209，全部取自响应 `usage` |
| 成本 | `prompt/1e6×输入价 + completion/1e6×输出价`；mock 价目 0，接真模型时按价目表算 |
| JSON | 4 次调用 `json_valid` 全 True |
| 密钥 | 代码/日志/仓库无明文，只有指纹 |

## 两个结论

1. **temperature=0 的"确定性"是契约，不是感觉**：同一输入两次跑，输出逐字节相同；调到 1 立刻出现方法名级别的差异。做评测时要固定 0，否则指标波动分不清是 prompt 变了还是采样抖了。
2. **成本必须从 `usage` 算，不能从字符数估**：同一份输入 `prompt_tokens` 四次都是 167，而 completion 在 38–42 之间波动——估字符数会把输出侧的差异吃掉。

## 没解决

- 真正接厂商的计费口径还没验（没有真实密钥）。
- 流式响应若不带末块 `usage`，脚本退化为按字符估算并标 `estimated: true`，这条降级路径只在本地端点上走过。
