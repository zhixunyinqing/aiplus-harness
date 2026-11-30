import hashlib
from baselines.data import read_dataset
import os
import shutil
from pathlib import Path

from baselines.model import Model, checkpoint_digest
from baselines.predict import predict as run_predict
from contestlib.decision import avoid_rejected_repeat, build_messages, parse_decision, training_limits
from contestlib.drift import compare_stats, dataset_stats
from contestlib.memory import load as load_memory, update as update_memory, historical_rates
from contestlib.runner import metric_value, train_candidate
from contestlib.state import load_state, save_state

PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
METRIC = {"A": ("macro_f1", "higher"), "B": ("rmse", "lower"), "C": ("rmse", "lower")}
_CACHE = {}


def parent_value(records, metric):
    value = None
    for item in records:
        if item.get("metric") != metric:
            continue
        if value is None:
            value = item.get("before")
        if item.get("selected") == "candidate":
            value = item.get("after")
    return value


def improved(before, after, direction):
    if before is None or after is None:
        return False
    return after > before if direction == "higher" else after < before


def train(rnd):
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    key = rnd.dataset_key
    train_path = rnd.task["public_projection"]["train_path"]
    validation_path = rnd.task["public_projection"]["validation_path"]
    task = rnd.task["task"]
    metric, direction = METRIC.get(key, ("macro_f1", "higher"))

    records, memory_path = load_state(rnd, work)
    memory = load_memory(memory_path)
    parent = work / "parent.npz"
    shutil.copyfile(_parent_path(rnd), parent)
    parent_sha = checkpoint_digest(parent)
    model = Model.load(parent)
    classes, seed = model.meta["classes"], int(model.meta["seed"])
    public_data = None
    try:
        if key in METRIC:
            train_data = read_dataset(train_path, task, classes, model.meta["paths"])
            validation_data = read_dataset(validation_path, task, classes, train_data["paths"])
            public_data = train_data, validation_data
        stats = dataset_stats(train_path, task, classes, data=public_data[0] if public_data else None)
        drift = compare_stats(stats, records[-1].get("stats") if records else None, task)
    except Exception as exc:
        stats = {}
        drift = {"available": False, "note": "统计不可用：%s" % type(exc).__name__}
    messages = build_messages(key, task, metric, direction, records, drift, model.meta["epochs"])
    reply = rnd.model(messages, max_tokens=min(400, rnd.max_output_tokens), temperature=0.2)
    decision = parse_decision(reply.text, key, "第 %d 轮：沿用父模型并小步微调。" % rnd.round_index)
    # The score includes CPU time, recovery and historical retention.
    # The model proposes the step; the harness bounds resource use.
    max_epochs, max_rate = training_limits(key)
    decision["epochs"] = min(decision["epochs"], max_epochs)
    decision["learning_rate"] = min(decision["learning_rate"], max_rate)

    if key == "C":
        decision["epochs"] = max(4, decision["epochs"])
        decision["change_summary"] += " 续训父网络，用训练样本按工况拟合有界输出残差。"
    if key == "A":
        decision["epochs"] = max(12, decision["epochs"])
    failure = None
    train_sha = validation_sha = None
    try:
        if public_data is None:
            train_sha = _file_digest(train_path)
            validation_sha = _file_digest(validation_path)
        else:
            train_sha, validation_sha = (data["sha256"] for data in public_data)
        avoid_rejected_repeat(decision, key, records, parent_sha, train_sha, validation_sha)
        output, report, used, attempts = train_candidate(
            key, train_path, validation_path, parent, decision, work,
            rnd.round_index, metric, rehearsal=memory, public_data=public_data)
        before = report["validation_before"].get(metric)
        after = metric_value(report, metric)
        rates = historical_rates(model, Model.load(output / "checkpoint.npz"), memory, metric, direction)
    except Exception as exc:
        failure = type(exc).__name__
        output, attempts = None, []
        rates = []
        before = after = parent_value(records, metric)
        used = {"epochs": 0, "learning_rate": 0.0,
                "hypothesis": decision["hypothesis"],
                "change_summary": "本轮训练异常（%s），保留父产物以完成轮次。" % failure,
                "reason": "%s 训练异常，按稳健策略不推进状态链。" % decision["reason"]}
    keep_parent = output is None or not improved(before, after, direction) or any(rate < .95 for rate in rates)
    record = {
        "round": rnd.round_index,
        "parent_sha": parent_sha,
        "train_sha": train_sha,
        "validation_sha": validation_sha,
        "metric": metric,
        "epochs": used["epochs"],
        "learning_rate": used["learning_rate"],
        "before": before,
        "after": after,
        "attempts": attempts,
        "historical_retention": rates,
        "hypothesis": used["hypothesis"],
        "change_summary": used["change_summary"],
        "reason": used["reason"],
        "drift": drift,
        "stats": stats,
        "artifact_dir": None if output is None else Path(output).name,
        "selected": "parent" if keep_parent else "candidate",
        "failure": failure,
    }
    configuration = {"epochs": used["epochs"], "learning_rate": used["learning_rate"],
                     "seed": seed, "drift": drift, "attempts": attempts,
                     "historical_retention": rates,
                     "resumed_from_parent": True, "parent_checkpoint_sha256": parent_sha,
                     "failure": failure}
    for field in ("selected_epoch", "evaluated_epochs"):
        if field in used:
            record[field] = configuration[field] = used[field]
    submitted = None if output is None else rnd.submit_candidate(
        output,
        hypothesis=used["hypothesis"],
        change_summary=used["change_summary"],
        configuration=configuration,
        seed=seed,
        checkpoint_paths=["checkpoint.npz"],
        code_paths=[],
        predict_argv=PREDICT_ARGV,
    )
    if submitted is None:
        keep_parent = True
        record["selected"] = "parent"
    state_checkpoint = parent if keep_parent else output / "checkpoint.npz"
    new_memory = work / "public_memory.npz"
    try:
        update_memory(memory, train_path, validation_path, model, new_memory, public_data=public_data)
    except Exception:
        new_memory = memory_path
    save_state(rnd, work, state_checkpoint, records + [record], new_memory)
    history_ids = [item["id"] for item in rnd.history()]
    summary = "%s %s -> %s；漂移=%s" % (metric, before, after, "是" if drift.get("drift") else "否")
    if keep_parent and output is not None:
        summary += "；候选未满足当前提升或历史保持率，保留父产物"
    elif output is None:
        summary += "；保留父产物"
    rnd.finish(
        selected_artifact_id=rnd.parent.artifact_id if keep_parent else submitted["artifact_id"],
        hypothesis=used["hypothesis"],
        change_summary=used["change_summary"],
        reason="%s 平台测量：%s。" % (used["reason"], summary),
        configuration=configuration,
        seed=seed,
        history_ids=history_ids,
        model_call_ids=list(rnd.call_ids),
    )


def predict(sample, model_dir):
    path = os.environ.get("CONTEST_ARTIFACT_PATH") or str(Path(model_dir) / "checkpoint.npz")
    key = str(Path(path).resolve())
    model = _CACHE.get(key)
    if model is None:
        model = Model.load(key)
        _CACHE.clear()
        _CACHE[key] = model
    return run_predict(model, sample.inputs)


def _file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parent_path(rnd):
    local = os.environ.get("CONTEST_PREVIOUS_DIR")
    if local:
        return rnd.parent.path("checkpoint.npz", local)
    return rnd.parent.path("checkpoint.npz")
