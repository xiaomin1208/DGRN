"""Load TEP and MFF matrices and scale them using the base session."""

import numpy as np
import torch
import config as cfg


def class_order(dataset, order_seed, sessions_T=5):
    """Default schedule, or a random permutation of the fault IDs with the same group sizes."""
    sched = cfg.SCHEDULES[dataset][sessions_T]
    if order_seed is None:
        return sched
    ids = [k for g in sched for k in g]
    faults = [k for k in ids if k != 0]
    rng = np.random.default_rng(order_seed)
    faults = [faults[i] for i in rng.permutation(len(faults))]
    flat = [0] + faults
    out, i = [], 0
    for g in sched:
        out.append(tuple(flat[i : i + len(g)]))
        i += len(g)
    return tuple(out)


def read_class(root, dataset, k, shot_seed=None):
    train_file = root / f"d{k:02d}.txt"
    test_file = root / f"d{k:02d}_te.txt"
    for path in (train_file, test_file):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Check --data-dir and the file names in README.md."
            )
    if train_file.samefile(test_file):
        raise ValueError(f"Train and test refer to the same file for class {k}")
    train = np.loadtxt(train_file, dtype=np.float32, ndmin=2)
    test = np.loadtxt(test_file, dtype=np.float32, ndmin=2)
    if dataset == "TEP":
        if k == 0 and train.shape == (52, 500):
            train = train.T
        widths = (52,)
        n, stride = (500, 1) if k == 0 else (480, 10)
        if k and len(test) == 960:
            test = test[160:]
        elif k and len(test) != 800:
            raise ValueError(f"{test_file} requires 960 raw or 800 fault rows")
    else:
        widths = (23, 24)
        n, stride = (200, 1) if k == 0 else (500, 50)
    if (
        train.shape[1] not in widths
        or test.shape[1] != train.shape[1]
        or len(train) < n
        or len(test) < 800
    ):
        raise ValueError(f"Unexpected {dataset} class {k} shapes {train.shape}, {test.shape}")
    if shot_seed is None or stride == 1:
        train = train[:n:stride]
    else:  # same shot count, drawn at random from the same first n rows
        rng = np.random.default_rng(shot_seed * 1000 + k)
        train = train[np.sort(rng.choice(n, len(range(0, n, stride)), replace=False))]
    test = test[:800]
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError(f"Non-finite data in {dataset} class {k}")
    return torch.from_numpy(train), torch.from_numpy(test)


def sessions(root, dataset, schedule, shot_seed=None):
    """Map fault IDs to consecutive indices in arrival order."""
    offset = 0
    for group in schedule:
        train, test = zip(*(read_class(root, dataset, k, shot_seed) for k in group))
        x, xt = torch.cat(train), torch.cat(test)
        y = torch.cat([torch.full((len(a),), i) for i, a in enumerate(train, offset)])
        yt = torch.arange(offset, offset + len(group)).repeat_interleave(800)
        if offset == 0:
            low = x.amin(0)
            scale = x.amax(0) - low
            scale[scale == 0] = 1
        if x.size(1) != len(low):
            raise ValueError("All sessions must use the same sensor columns")
        yield (x - low) / scale, y, (xt - low) / scale, yt
        offset += len(group)
