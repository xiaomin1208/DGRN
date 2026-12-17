"""Run the DGRN protocol, keeping each completed seed in a separate local file."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import config as cfg
from data import class_order
from prepare_data import prepare
from protocol import plan
from summarize import summarize
from training import run


def fingerprint():
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in (
        "config",
        "data",
        "model",
        "replay",
        "training",
        "protocol",
        "prepare_data",
        "reproduce",
    ):
        h.update((root / f"{name}.py").read_text(encoding="utf8").encode())
    return h.hexdigest()


def validate(job, result):
    schedule = class_order(job.dataset, job.order, job.sessions)
    expected = (job.dataset, job.seed, job.variant, cfg.EPOCHS, job.order, job.shot)
    fields = ("dataset", "seed", "variant", "epochs", "order_seed", "shot_seed")
    if (
        tuple(result.get(k) for k in fields) != expected
        or tuple(map(tuple, result["order"])) != schedule
    ):
        raise ValueError(f"Unexpected configuration for {job}")
    rows = result["sessions"]
    if len(rows) != job.sessions:
        raise ValueError(f"Incomplete sessions for {job}")
    for t, row in enumerate(rows):
        if row["session"] != t or row["fusion_weight"] != 0 or not 0 <= row["oa"] <= 100:
            raise ValueError(f"Invalid network evaluation for {job}")
        if len(row["per_class"]) != sum(map(len, schedule[: t + 1])):
            raise ValueError(f"Incorrect class count for {job}")
    if not np.isclose(result["avg_oa"], np.mean([row["oa"] for row in rows])):
        raise ValueError(f"Inconsistent session mean for {job}")
    if job.noise and set(rows[-1]["noise"]) != set(map(str, job.noise)):
        raise ValueError(f"Missing noise evaluations for {job}")


def execute(job, root, device):
    # A sweep changes one parameter for one job. Restore it even if training fails.
    if job.parameter:
        original = getattr(cfg, job.parameter)
        setattr(cfg, job.parameter, job.value)
    try:
        settings = {k: v for k, v in vars(cfg).items() if k.isupper()}
        result = run(
            job.dataset,
            root,
            job.variant,
            job.seed,
            cfg.EPOCHS,
            device,
            noise_levels=job.noise,
            order_seed=job.order,
            sessions_T=job.sessions,
            shot_seed=job.shot,
            report_fusion=job.group == "dgrn",
        )
        validate(job, result)
        return {
            "job": asdict(job),
            "settings": settings,
            "run": result,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        }
    finally:
        if job.parameter:
            setattr(cfg, job.parameter, original)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("main", "paper", "all"), default="main")
    p.add_argument("--dataset", choices=cfg.DATA_DIRS)
    p.add_argument("--data-root", type=Path, default=Path("datasets"))
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--device", choices=("cpu", "cuda"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="List jobs without downloading or training"
    )
    mode.add_argument(
        "--summarize-only", action="store_true", help="Require a complete set of local runs"
    )
    args = p.parse_args()
    datasets = [args.dataset] if args.dataset else list(cfg.DATA_DIRS)
    jobs = list(plan(args.suite, datasets))
    print(f"{args.suite}: {len(jobs)} runs")
    if args.dry_run:
        for job in jobs:
            print(job.path(args.output))
        return
    roots = {d: args.data_root / Path(cfg.DATA_DIRS[d]).name for d in datasets}
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not args.summarize_only:
        if device == "cuda" and not torch.cuda.is_available():
            p.error("CUDA unavailable")
        for dataset, root in roots.items():
            prepare(dataset, root, download=True)
    digest = fingerprint()
    results = {}
    for i, job in enumerate(jobs, 1):
        path = job.path(args.output)
        if path.exists():
            payload = json.loads(path.read_bytes())
            if payload["source"] != digest or payload["job"] != asdict(job):
                raise ValueError(
                    f"Unmatched cached run {path}. Choose a separate --output directory."
                )
            validate(job, payload["run"])
        elif args.summarize_only:
            raise FileNotFoundError(f"Missing {path}. Run the suite before summarizing.")
        else:
            print(f"[{i}/{len(jobs)}] {path}", flush=True)
            payload = execute(job, roots[job.dataset], device)
            payload["source"] = digest
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(payload, allow_nan=False, indent=2), encoding="utf8")
            tmp.replace(path)
        results[job] = payload["run"]
    dest = args.output / "tables" / args.suite / (args.dataset or "both")
    summarize(results, args.suite, datasets, dest)
    print(f"Tables saved in {dest}")


if __name__ == "__main__":
    main()
