"""Default DGRN hyperparameters and incremental class schedules."""

# Alternative session settings (same class order, same base session, fewer/larger increments)
SCHEDULES = {
    "TEP": {
        5: ((0, 1), (2, 4), (6, 7), (8, 12), (14, 18)),
        3: ((0, 1), (2, 4, 6, 7), (8, 12, 14, 18)),
        2: ((0, 1), (2, 4, 6, 7, 8, 12, 14, 18)),
    },
    "MFF": {5: ((0,), (1,), (2,), (3,), (4,)), 3: ((0,), (1, 2), (3, 4)), 2: ((0,), (1, 2, 3, 4))},
}
DATA_DIRS = {"TEP": "datasets/TE", "MFF": "datasets/MFF"}
SEEDS = (66, 1000069, 2000072, 3000075, 4000078)

INPUT_TRANSFORM = "none"  # applied after base-session min-max scaling ('none' to disable)

# Optimisation
EPOCHS = 500
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Covariance-aware statistical replay (stored per class: mean + shrinkage covariance)
REPLAY_PER_CLASS = 500  # M_k, pseudo-samples drawn per class and session
SHRINKAGE = 0.1  # gamma in Sigma_k = (1-gamma) S_k + gamma * tr(S_k)/d * I
POOLED_SHRINK = 0.0  # beta: extra shrinkage toward the mean covariance of all stored classes
EXTRACTOR_NORM = "ln"  # 'ln' or 'none' after the first extractor layer
FUSION_WEIGHT = 0.0  # w: p = (1-w) p_net + w p_stat (statistical head from stored class Gaussians)
FUSION_REPORT = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)  # extra weights evaluated for analysis only
ISO_STD = 0.05  # only for the fixed-radius ablation

# Disentangled domain adaptation
DOMAIN_STDS = (0.0, 0.1, 0.3)  # perturbation levels of the shared features
TEMPERATURE = 0.25
LAMBDA_DIS = 1.0
LAMBDA_CAMC = 0.8
ALPHA_REC = 1.0
ALPHA_DC = 0.1
ALPHA_IE = 0.1
ALPHA_SEP = 0.1
ALPHA_P = 0.01


# Variant overrides are applied on top of the base training recipe.
BASE = dict(
    replay="cov",
    space="input",
    dda=True,
    camc="novelty",
    plain_ce=True,
    aug_new=True,
    shrink=None,
    m=None,
    epochs=None,
    domain_stds=None,
    lambda_camc=None,
)
VARIANTS = {
    "dgrn": {},
    "no_dda": dict(dda=False),
    "no_camc": dict(camc="none"),
    "balanced_ce": dict(camc="equal", plain_ce=False),
    "equal_camc": dict(camc="equal"),
    "no_aug_new": dict(aug_new=False),
    "net_only": dict(fusion=0.0),  # discriminative network alone
    "stat_only": dict(fusion=1.0),  # statistical head alone (same trained run as dgrn)
    # Replay-strategy ablations: statistical head disabled so only the replay differs.
    "replay_cov_net": dict(fusion=0.0),
    "replay_diag": dict(replay="diag", fusion=0.0),
    "replay_pass": dict(replay="pass", fusion=0.0),  # PASS: one isotropic radius from base classes
    "replay_fixed": dict(replay="fixed", fusion=0.0),  # isotropic std 0.05
    "replay_mean": dict(replay="mean", fusion=0.0),  # repeated prototype only
    "replay_sample": dict(replay="sample", fusion=0.0),  # stores raw historical records (reference)
    "replay_none": dict(replay="none", camc="none"),
    "replay_none_camc": dict(replay="none"),
    "feat_cov": dict(
        space="feature",
    ),  # stats in shared space, frozen G_FE
    "feat_fixed": dict(space="feature", replay="fixed"),
    "pass_full": dict(
        replay="pass", dda=False, camc="none", fusion=0.0
    ),  # shared radius and plain CE only, without PASS self-supervision
}
