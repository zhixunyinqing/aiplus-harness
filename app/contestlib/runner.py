from baselines.train import train_run
from contestlib.memory import historical_rates


def metric_value(report, metric):
    return report["validation_after"].get(metric)


def train_candidate(profile, train_path, validation_path, parent, decision, work, round_index, metric,
                    rehearsal=None, public_data=None):
    output = work / ("round-%02d" % round_index)
    attempts = []

    def select_epoch(parent_model, model, epoch, before, after):
        old, new = before[metric], after[metric]
        higher = profile == "A"
        rates = historical_rates(parent_model, model, rehearsal, metric, "higher" if higher else "lower")
        # Compare proportional improvements so groups with larger errors do not dominate.
        current_gain = (old - new) / max(old, 1e-12)
        if higher:
            current_gain = -current_gain
        gains = [current_gain] + [1 - 1 / max(rate, 1e-12) for rate in rates]
        eligible = current_gain > 0 and all(rate >= .95 for rate in rates)
        rank = (eligible, min(gains), sum(gains) / len(gains), -epoch)
        attempts.append({"label": "epoch-checkpoint", "epochs": epoch,
                         "learning_rate": decision["learning_rate"], "after": new,
                         "historical_retention": rates, "eligible": eligible})
        stop = eligible and current_gain >= .005 and min(gains) >= 0
        return rank, stop

    report = train_run(profile, train_path, validation_path, output, resume=parent,
                       epochs=decision["epochs"], learning_rate=decision["learning_rate"],
                       stage_id="round-%d" % round_index, rehearsal=rehearsal,
                       public_data=public_data, select_epoch=select_epoch if profile in ("A", "C") else None)
    used = dict(decision)
    if profile in ("A", "C"):
        used["selected_epoch"] = report["selected_epoch"]
        used["evaluated_epochs"] = report["evaluated_epochs"]
        used["change_summary"] += " 同一次续训实际评测 %d 个 epoch，候选取第 %d 个。" % (
            used["evaluated_epochs"], used["selected_epoch"])
    else:
        attempts.append({"label": "primary", "epochs": decision["epochs"],
                         "learning_rate": decision["learning_rate"], "after": metric_value(report, metric)})
    return output, report, used, attempts
