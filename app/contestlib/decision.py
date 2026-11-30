import json
import math
import re

DEFAULTS = {
    "A": {"epochs": 5, "learning_rate": 0.001},
    "B": {"epochs": 5, "learning_rate": 0.0005},
    "C": {"epochs": 5, "learning_rate": 0.0005},
}

SYSTEM = (
    "你是工业模型自训练系统的决策模块。根据公开验证结果和历史轮次，给下一轮续训提出一个可执行的改动。"
    "只输出一个 JSON 对象，不要输出解释或代码块，字段为："
    "epochs(整数)、learning_rate(数字)，具体范围见任务消息；"
    "hypothesis(本轮假设，不超过 60 字)、change_summary(相对父模型改了什么，不超过 60 字)、"
    "reason(依据哪条历史证据做此决定，不超过 60 字)。"
)

def training_limits(dataset):
    if dataset == "C":
        return 8, .002
    return (20, .003) if dataset == "A" else (3, .0005)


def build_messages(dataset, task, metric, direction, records, drift, parent_epochs):
    max_epochs, max_rate = training_limits(dataset)
    lines = [
        "数据集：%s，任务：%s，主指标：%s（%s）。" % (dataset, task, metric, direction),
        "父模型累计轮次：%s。" % parent_epochs,
        "epochs 取整数 2–%d，learning_rate 范围 0.0001–%.4f。" % (max_epochs, max_rate),
    ]
    if dataset == "C":
        lines.append("父网络继续 Adam 训练，每个候选周期用当前及回放训练样本校正工况残差。实际训练 4–8 个周期内择优，可早停。")
    if dataset == "A":
        lines.append("候选训练预算 12–20 个周期，逐周期核对 Macro-F1 及历史保持率，可早停。")
    if drift:
        lines.append("数据漂移信号：%s" % json.dumps(drift, ensure_ascii=False, sort_keys=True))
    if records:
        lines.append("历史轮次（最近 3 轮）：")
        for item in records[-3:]:
            lines.append(json.dumps({
                "round": item.get("round"),
                "epochs": item.get("epochs"),
                "learning_rate": item.get("learning_rate"),
                "before": item.get("before"),
                "after": item.get("after"),
                "selected": item.get("selected"),
                "hypothesis": str(item.get("hypothesis") or "")[:60],
            }, ensure_ascii=False, sort_keys=True))
    else:
        lines.append("历史轮次：无，这是本次运行的第一轮。")
    lines.append("请给出本轮唯一改动，并保证 epochs 与 learning_rate 落在允许区间内。")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def avoid_rejected_repeat(decision, dataset, records, parent_sha, train_sha, validation_sha):
    """Keep the proposed epoch count and try a smaller step after a rejection."""
    rejected = {
        (record.get("epochs"), record.get("learning_rate"))
        for record in records
        if record.get("selected") == "parent" and not record.get("failure")
        and record.get("parent_sha") == parent_sha
        and record.get("train_sha") == train_sha
        and record.get("validation_sha") == validation_sha
    }
    epochs, proposed = decision["epochs"], decision["learning_rate"]
    if (epochs, proposed) not in rejected:
        return
    rate = proposed
    while rate > .0001:
        rate = max(.0001, round(rate / 2, 8))
        if (epochs, rate) not in rejected:
            decision["learning_rate"] = rate
            decision["change_summary"] += " 同一父模型和数据上的原参数已被拒绝，本次降低学习率至 %.8g。" % rate
            return
    max_epochs, max_rate = training_limits(dataset)
    for count in range(2, max_epochs + 1):
        for rate_step in range(1, round(max_rate / .0001) + 1):
            rate = rate_step / 10000
            if (count, rate) not in rejected:
                decision.update(epochs=count, learning_rate=rate)
                decision["change_summary"] += " 原参数已被拒绝，本次试跑 %d 个训练周期，学习率 %.4f。" % (count, rate)
                return


def parse_decision(text, dataset, fallback_reason):
    base = dict(DEFAULTS.get(dataset, DEFAULTS["A"]))
    data = _extract_json(text)
    result = {
        "epochs": base["epochs"],
        "learning_rate": base["learning_rate"],
        "hypothesis": "延续父模型并微调优化超参数",
        "change_summary": "使用基线网络结构，仅调整训练轮次与学习率",
        "reason": fallback_reason,
    }
    if not isinstance(data, dict):
        return result
    epochs = _number(data.get("epochs"))
    if epochs is not None:
        result["epochs"] = max(2, min(20, int(epochs)))
    rate = _number(data.get("learning_rate"))
    if rate is not None and rate > 0:
        result["learning_rate"] = max(0.0001, min(0.005, rate))
    for key in ("hypothesis", "change_summary", "reason"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            result[key] = value.strip()[:120]
    return result


def _number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _extract_json(text):
    if not isinstance(text, str):
        return None
    cleaned = re.sub(r"```(?:json)?", "", text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return None
