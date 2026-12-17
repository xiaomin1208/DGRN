"""Run DGRN on an incremental fault diagnosis dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import config as cfg
from data import class_order, sessions
from training import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=cfg.SCHEDULES)
    parser.add_argument("--data-dir", type=Path, help="Folder containing the class files")
    parser.add_argument(
        "--check-data", action="store_true", help="Validate inputs and exit before training"
    )
    parser.add_argument("--variant", choices=cfg.VARIANTS, default="dgrn")
    parser.add_argument("--sessions", type=int, choices=(5, 3, 2), default=5)
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS, help="Epochs per session")
    parser.add_argument("--seeds", type=int, nargs="+", default=cfg.SEEDS)
    parser.add_argument("--order-seed", type=int, help="Shuffle the order of fault classes")
    parser.add_argument("--shot-seed", type=int, help="Sample fault rows without replacement")
    parser.add_argument(
        "--noise", type=float, nargs="+", default=(), help="Test noise levels in the final session"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--out", type=Path, help="Optional local JSON output path")
    args = parser.parse_args()
    root = args.data_dir or Path(cfg.DATA_DIRS[args.dataset])
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be unsigned 32-bit integers")
    if any(s is not None and s < 0 for s in (args.shot_seed, args.order_seed)):
        parser.error("Sampling seeds must be nonnegative")
    if any(not np.isfinite(s) or s < 0 for s in args.noise):
        parser.error("Noise levels must be finite and nonnegative")
    if args.check_data:
        schedule = class_order(args.dataset, args.order_seed, args.sessions)
        batches = sessions(root, args.dataset, schedule, args.shot_seed)
        for i, (x, _, xt, _) in enumerate(batches):
            print(
                f"Session {i + 1} classes={schedule[i]} train={len(x)} test={len(xt)} sensors={x.shape[1]}"
            )
        return

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check your PyTorch installation or use --device cpu.")
    runs = [
        run(
            args.dataset,
            root,
            args.variant,
            seed,
            args.epochs,
            device,
            noise_levels=args.noise,
            order_seed=args.order_seed,
            sessions_T=args.sessions,
            shot_seed=args.shot_seed,
        )
        for seed in args.seeds
    ]
    averages = [r["avg_oa"] for r in runs]
    print(f"Mean OA across {len(runs)} run(s) = {np.mean(averages):.2f}%")
    if len(runs) > 1:
        print(f"Sample standard deviation = {np.std(averages, ddof=1):.2f} percentage points")
    if args.out:
        settings = {k: v for k, v in vars(cfg).items() if k.isupper()}
        report = {
            "device": device,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "settings": settings,
            "runs": runs,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
