"""Small, bounded rehearsal set from public train data; validation is measurement only."""
from pathlib import Path
import numpy as np
from baselines.data import read_dataset
from baselines.train import metrics

MAX_TRAIN = 512
MAX_VALIDATION = 768


def load(path):
    if not path or not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def sample(x, y, limit, classification):
    if len(y) <= limit:
        return x, y
    # Deterministic target-stratified sampling, independent of IDs and order.
    groups = np.unique(y) if classification else np.unique(np.quantile(y, np.linspace(0, 1, 9)))
    if classification:
        order = np.concatenate([np.flatnonzero(y == group)[np.linspace(0, sum(y == group)-1,
            max(1, limit // len(groups)), dtype=int)] for group in groups])
    else:
        order = np.argsort(y)[np.linspace(0, len(y)-1, limit, dtype=int)]
    return x[order[:limit]], y[order[:limit]]


def current(path, task, classes, paths):
    data = read_dataset(path, task, classes, paths)
    return summarize(data, task)


def summarize(data, task, limit=128):
    x, y = sample(data['x'], data['y'], limit, task == 'classification')
    return x, y, data['sha256']


def update(prior, train_path, validation_path, model, output, public_data=None):
    task = model.meta['task']; classes = model.meta['classes']; paths = model.meta['paths']
    if public_data is None:
        tx, ty, train_sha = current(train_path, task, classes, paths)
        vx, vy, val_sha = current(validation_path, task, classes, paths)
    else:
        train, validation = public_data
        tx, ty, train_sha = summarize(train, task, 1536 if model.meta.get("profile") == "C" else 128)
        vx, vy, val_sha = summarize(validation, task)
    if prior is not None:
        old_train_sha = str(prior['train_sha'])
        old_val_sha = str(prior['val_sha'])
        if old_train_sha != train_sha:
            tx = np.concatenate((prior['tx'], tx)); ty = np.concatenate((prior['ty'], ty))
        else:
            tx, ty = prior['tx'], prior['ty']
        if old_val_sha != val_sha:
            vx = np.concatenate((prior['vx'], vx)); vy = np.concatenate((prior['vy'], vy))
            groups = np.concatenate((prior['groups'], np.full(len(vy)-len(prior['vy']),
                int(prior['groups'].max())+1, dtype=np.int16)))
        else:
            vx, vy, groups = prior['vx'], prior['vy'], prior['groups']
    else:
        groups = np.zeros(len(vy), dtype=np.int16)
    tx, ty = sample(tx, ty, 6144 if model.meta.get("profile") == "C" else MAX_TRAIN, task == 'classification')
    if len(vy) > MAX_VALIDATION:
        # Give each historical phase equal representation.
        indices = np.concatenate([np.flatnonzero(groups == g)[np.linspace(0, sum(groups == g)-1,
            max(1, MAX_VALIDATION // len(np.unique(groups))), dtype=int)] for g in np.unique(groups)])
        indices = indices[:MAX_VALIDATION]
        vx, vy, groups = vx[indices], vy[indices], groups[indices]
    np.savez_compressed(output, tx=tx, ty=ty, vx=vx, vy=vy, groups=groups,
        train_sha=np.array(train_sha), val_sha=np.array(val_sha))


def historical_rates(parent, candidate, memory, metric, direction):
    if memory is None:
        return []
    rates = []
    for group in np.unique(memory['groups']):
        chosen = memory['groups'] == group
        historical = {'x': memory['vx'][chosen], 'y': memory['vy'][chosen]}
        before = metrics(parent, historical)[metric]
        after = metrics(candidate, historical)[metric]
        if direction == 'higher':
            rate = after / before if before else 1.0
        else:
            rate = before / after if after else 1.0
        rates.append(rate)
    return rates
