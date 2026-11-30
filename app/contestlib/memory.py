from pathlib import Path

import numpy as np

from baselines.data import read_dataset

MAX_TRAIN = 6144


def load(path):
    if not path or not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def sample(x, y, limit, classification):
    if len(y) <= limit:
        return x, y
    if classification:
        groups = np.unique(y)
        per = max(1, limit // len(groups))
        order = np.concatenate([np.flatnonzero(y == group)[
            np.linspace(0, int(np.sum(y == group)) - 1, per, dtype=int)] for group in groups])
    else:
        order = np.argsort(y)[np.linspace(0, len(y) - 1, limit, dtype=int)]
    return x[order[:limit]], y[order[:limit]]


def update(prior, train_path, model, output, public_data=None):
    task, classes = model.meta["task"], model.meta["classes"]
    if public_data is None:
        data = read_dataset(train_path, task, classes, model.meta["paths"])
    else:
        data = public_data[0]
    x, y = sample(data["x"], data["y"], MAX_TRAIN, task == "classification")
    if prior is not None and str(prior["train_sha"]) != data["sha256"]:
        x = np.concatenate((prior["tx"], x))
        y = np.concatenate((prior["ty"], y))
    x, y = sample(x, y, MAX_TRAIN, task == "classification")
    np.savez_compressed(output, tx=x, ty=y, train_sha=np.array(data["sha256"]))
