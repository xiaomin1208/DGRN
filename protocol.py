"""Experiment definitions shared by the runner and the table generator."""

from dataclasses import dataclass

import config as cfg

NOISE = (0.0, 0.01, 0.03, 0.05, 0.1)
MODULES = ("replay_none", "no_camc", "replay_none_camc", "no_dda", "dgrn")
REPLAY = (
    "replay_cov_net",
    "replay_pass",
    "replay_sample",
    "pass_full",
    "replay_none",
    "replay_none_camc",
    "feat_cov",
)
CONTROLS = ("equal_camc", "balanced_ce")
OTHER = ("no_aug_new", "replay_diag", "replay_fixed", "replay_mean", "feat_fixed")
SWEEPS = {
    "SHRINKAGE": (0.01, 0.05, 0.1, 0.3, 0.5),
    "POOLED_SHRINK": (0.0, 0.1, 0.3),
    "REPLAY_PER_CLASS": (50, 100, 200, 500, 1000),
    "LAMBDA_CAMC": (0.0, 0.2, 0.5, 0.8, 1.0),
}


@dataclass(frozen=True)
class Job:
    dataset: str
    seed: int
    variant: str = "dgrn"
    sessions: int = 5
    order: int | None = None
    shot: int | None = None
    parameter: str = ""
    value: float | int | None = None

    @property
    def group(self):
        if self.order is not None:
            return f"order_{self.order}"
        if self.shot is not None:
            return f"shot_{self.shot}"
        if self.parameter:
            return f"{self.parameter}_{self.value}"
        if self.sessions != 5:
            return f"{self.variant}_T{self.sessions}"
        return self.variant

    @property
    def noise(self):
        return NOISE if self.group in ("dgrn", "no_dda") else ()

    def path(self, root):
        return root / "runs" / self.dataset / self.group / f"{self.seed}.json"


def plan(suite, datasets):
    """Schedule shared rows once, retaining independent replay-control trials."""
    for dataset in datasets:
        for seed in cfg.SEEDS:
            yield Job(dataset, seed)
        if suite == "main":
            continue
        variants = dict.fromkeys(MODULES + CONTROLS + REPLAY + (OTHER if suite == "all" else ()))
        for variant in variants:
            if variant != "dgrn":
                for seed in cfg.SEEDS:
                    yield Job(dataset, seed, variant)
        for count in (3, 2):
            for variant in ("dgrn", "no_camc"):
                for seed in cfg.SEEDS:
                    yield Job(dataset, seed, variant, count)
        for index in range(1, 6):
            for seed in cfg.SEEDS[:3]:
                yield Job(dataset, seed, order=index)
                if suite == "all":
                    yield Job(dataset, seed, shot=index)
        if suite == "all":
            for key, values in SWEEPS.items():
                for value in values:
                    if value != getattr(cfg, key):
                        for seed in cfg.SEEDS[:3]:
                            yield Job(dataset, seed, parameter=key, value=value)
