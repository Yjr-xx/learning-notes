#!/usr/bin/env python3
"""Prompt 工程评测：同一批 20 条摘要，三版 prompt，对比合规率 / 覆盖率 / token 成本。

三版差异只有一处：
  ① 基础版：user 里一句任务描述（"把摘要整理成要点表"），无 system、无字段约束；
  ② 加 system 角色 + JSON 字段约束（task/method/dataset/finding）；
  ③ 在 ② 之上再给一条 few-shot 示例。

密钥从环境变量 DEEPSEEK_API_KEY 读（或由环境变量 DEEPSEEK_ENV_FILE 指定的 .env 文件），不入代码、不入日志、不打印。
"""
import json
import os
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.environ.get("DEEPSEEK_ENV_FILE", ".env")
API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
FIELDS = ["task", "method", "dataset", "finding"]

# 每百万 token 的美元价（deepseek-chat）
PRICE_IN, PRICE_OUT = 0.27, 1.10


def load_key():
    k = os.environ.get("DEEPSEEK_API_KEY")
    if k:
        return k.strip()
    for line in open(ENV_PATH, encoding="utf-8"):
        if line.strip().startswith("DEEPSEEK_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no api key")


FEWSHOT_USER = ("论文摘要：本文提出一种基于图注意力的小目标检测方法，在 DOTA 上较基线提升 3.2 mAP。")
FEWSHOT_ASSISTANT = json.dumps(
    {"task": "小目标检测", "method": "图注意力网络", "dataset": "DOTA", "finding": "mAP 提升 3.2"},
    ensure_ascii=False)


def build_messages(version: str, abstract: str):
    if version == "v1":
        return [{"role": "user", "content": "把下面这段论文摘要整理成要点表：\n" + abstract}]
    if version == "v2":
        return [
            {"role": "system", "content": "你是遥感论文阅读助手。只输出 JSON 对象，字段为 task, method, dataset, finding；"
                                          "每个字段不超过 30 个中文字；不要输出任何其他文字。"},
            {"role": "user", "content": abstract},
        ]
    # v3 = v2 + one few-shot
    return [
        {"role": "system", "content": "你是遥感论文阅读助手。只输出 JSON 对象，字段为 task, method, dataset, finding；"
                                      "每个字段不超过 30 个中文字；不要输出任何其他文字。"},
        {"role": "user", "content": FEWSHOT_USER},
        {"role": "assistant", "content": FEWSHOT_ASSISTANT},
        {"role": "user", "content": abstract},
    ]


def call(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": 300}).encode()
    req = urllib.request.Request(API_URL, data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read().decode())
    return d["choices"][0]["message"]["content"].strip(), d.get("usage", {})


def parse_fields(text):
    """返回 (能否解析为 JSON, 四字段中非空的个数)。容忍 ```json 包裹与前缀文字。"""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t.split("\n", 1)[1] if "\n" in t else t
    try:
        obj = json.loads(t)
    except Exception:
        # 尝试找第一对花括号
        try:
            s = t[t.index("{"): t.rindex("}") + 1]
            obj = json.loads(s)
        except Exception:
            return False, 0
    if not isinstance(obj, dict):
        return False, 0
    filled = sum(1 for f in FIELDS if str(obj.get(f, "")).strip())
    return True, filled


KEY = load_key()
summaries = json.load(open(os.path.join(HERE, "summaries.json"), encoding="utf-8"))
results = {"v1": [], "v2": [], "v3": []}

for i, item in enumerate(summaries, 1):
    for v in ("v1", "v2", "v3"):
        msgs = build_messages(v, item["abstract"])
        for attempt in range(3):
            try:
                text, usage = call(msgs)
                break
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
                if attempt == 2:
                    text, usage = f"ERROR: {e}", {}
                time.sleep(2 * (attempt + 1))
        ok, filled = parse_fields(text)
        results[v].append({
            "i": i, "title": item["title"][:80],
            "raw": text[:600], "json_ok": ok, "filled_fields": filled,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        })
    print(f"[{i}/20] done", flush=True)

summary = {}
for v in ("v1", "v2", "v3"):
    rows = results[v]
    n = len(rows)
    summary[v] = {
        "n": n,
        "json_ok_rate": round(sum(r["json_ok"] for r in rows) / n, 3),
        "full_field_rate": round(sum(1 for r in rows if r["filled_fields"] == 4) / n, 3),
        "avg_filled_fields": round(sum(r["filled_fields"] for r in rows) / n, 2),
        "avg_total_tokens": round(sum(r["total_tokens"] for r in rows) / n, 1),
        "cost_usd_per_call": round(
            sum(r["prompt_tokens"] for r in rows) / n / 1e6 * PRICE_IN +
            sum(r["completion_tokens"] for r in rows) / n / 1e6 * PRICE_OUT, 8),
    }

out = {"model": MODEL, "n_summaries": len(summaries), "summary": summary, "details": results}
json.dump(out, open(os.path.join(HERE, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
