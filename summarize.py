"""Generate local tables from complete sets of per-seed network predictions."""

import csv
from collections import defaultdict
from statistics import mean, stdev

import config as cfg
from protocol import CONTROLS, MODULES, NOISE, OTHER, REPLAY, SWEEPS, plan


def oa(row):
    """Older runs stored network predictions under the zero-fusion key."""
    if "0.0" in row.get("fusion", {}):
        return row["fusion"]["0.0"]
    if row.get("fusion_weight", 0) != 0:
        raise ValueError("Network-only accuracy unavailable")
    return row["oa"]


def average(run):
    return mean(map(oa, run["sessions"]))


def stats(values):
    values = list(values)
    return [mean(values), stdev(values)]


def summarize(results, suite, datasets, dest):
    jobs = list(plan(suite, datasets))
    if set(results) != set(jobs):
        raise ValueError("Run set differs from the selected protocol")
    dest.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for job in jobs:
        groups[job.dataset, job.group].append(results[job])

    def write(name, headers, rows):
        with (dest / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers.split())
            for row in rows:
                writer.writerow([f"{v:.2f}" if isinstance(v, float) else v for v in row])

    def summary(dataset, key):
        runs = groups[dataset, key]
        columns = zip(*(r["sessions"] for r in runs), strict=True)
        return [dataset, key, *[mean(map(oa, col)) for col in columns], *stats(map(average, runs))]

    detailed = "dataset variant S1 S2 S3 S4 S5 mean_oa seed_sd"
    write("table2_dgrn", detailed, (summary(d, "dgrn") for d in datasets))
    write(
        "per_seed",
        "dataset setting seed sessions mean_oa final_oa",
        (
            [j.dataset, j.group, j.seed, j.sessions, average(r), oa(r["sessions"][-1])]
            for j, r in results.items()
        ),
    )
    write(
        "noise",
        "dataset variant sigma final_oa seed_sd",
        (
            [d, k, str(s), *stats(oa(r["sessions"][-1]["noise"][str(s)]) for r in runs)]
            for (d, k), runs in groups.items()
            if k in ("dgrn", "no_dda")
            for s in NOISE
        ),
    )
    if suite == "main":
        return

    write("table3_modules", detailed, (summary(d, k) for d in datasets for k in MODULES))
    write("classification_controls", detailed, (summary(d, k) for d in datasets for k in CONTROLS))
    write(
        "table4_sessions",
        "dataset sessions variant mean_oa seed_sd",
        (
            [d, t, v, *stats(map(average, groups[d, v if t == 5 else f"{v}_T{t}"]))]
            for d in datasets
            for t in (5, 3, 2)
            for v in ("no_camc", "dgrn")
        ),
    )
    replay_rows = []
    for d in datasets:
        for key in REPLAY:
            runs = groups[d, key]
            budgets = {r["sessions"][-1]["memory_bytes"] for r in runs}
            if len(budgets) != 1:
                raise ValueError(f"Inconsistent memory budget for {d}/{key}")
            recipe = {**cfg.BASE, **cfg.VARIANTS[key]}
            replay_rows.append(
                [
                    d,
                    key,
                    int(recipe["dda"]),
                    int(recipe["camc"] != "none"),
                    *stats(map(average, runs)),
                    budgets.pop(),
                ]
            )
    write("table5_replay", "dataset variant dda camc mean_oa seed_sd fp32_bytes", replay_rows)

    variations = []
    for d in datasets:
        for kind in ("order", "shot") if suite == "all" else ("order",):
            points = [mean(map(average, groups[d, f"{kind}_{i}"])) for i in range(1, 6)]
            variations.append([d, kind, *points, *stats(points)])
    write("robustness", "dataset factor set1 set2 set3 set4 set5 mean_oa setting_sd", variations)
    if suite != "all":
        return
    write("additional_ablations", detailed, (summary(d, k) for d in datasets for k in OTHER))
    sensitivity = []
    for d in datasets:
        base = groups[d, "dgrn"][:3]
        for key, values in SWEEPS.items():
            for value in values:
                runs = base if value == getattr(cfg, key) else groups[d, f"{key}_{value}"]
                sensitivity.append([d, key, str(value), *stats(map(average, runs))])
        for weight in cfg.FUSION_REPORT:
            scores = [mean(s["fusion"][str(weight)] for s in r["sessions"]) for r in base]
            sensitivity.append([d, "FUSION_WEIGHT", str(weight), *stats(scores)])
    write("sensitivity", "dataset parameter value mean_oa seed_sd", sensitivity)
    weights = []
    for d in datasets:
        for t, rows in enumerate(zip(*(r["sessions"] for r in groups[d, "dgrn"]), strict=True)):
            available = [s["camc_weights"] for s in rows if "camc_weights" in s]
            if not available or any(w != available[0] for w in available):
                raise ValueError(f"Missing or inconsistent CAMC weights at {d} session {t + 1}")
            classes = [k for group in cfg.SCHEDULES[d][5][: t + 1] for k in group]
            weights.extend(
                [d, t + 1, k, format(w, ".10g")] for k, w in zip(classes, available[0], strict=True)
            )
    write("camc_weights", "dataset session class_id weight", weights)
