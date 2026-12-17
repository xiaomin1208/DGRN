# DGRN

PyTorch implementation of the Disentangled Generative Replay Network for few-shot class-incremental fault diagnosis.

DGRN learns new fault classes in a sequence of sessions. It separates fault-relevant and fault-irrelevant features, draws sensor vectors from class-specific Gaussian distributions, and weights the classification loss by class frequency and novelty. The default classifier uses the fault-relevant branch at inference.

## Installation

Use Python 3.11 in a fresh environment. Install [PyTorch](https://pytorch.org/get-started/locally/) for your CPU or CUDA version and NumPy. For example, the following commands set up a CPU environment.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy
python train.py --help
```

Run the commands from the repository root. Training uses CUDA when available. Use `--device cpu` to select the CPU explicitly.

## Prepare the data

Supply the Tennessee Eastman Process (TEP) or Multiphase Flow Facility (MFF) matrices locally. Each class needs a training file `dXX.txt` and a separate test file `dXX_te.txt`, where `XX` is the two-digit class ID. Use whitespace-separated numbers with one sensor vector per row, no header and no label column.

| Dataset | Default directory | Class IDs by session | Sensor columns |
| --- | --- | --- | --- |
| TEP | `datasets/TE/` | `(0, 1)`, `(2, 4)`, `(6, 7)`, `(8, 12)`, `(14, 18)` | 52 |
| MFF | `datasets/MFF/` | `(0)`, `(1)`, `(2)`, `(3)`, `(4)` | 23 in the reference setup. The loader also accepts 24 if consistent across files. |

Class 0 is normal operation. The loader fits min–max scaling once on the base training session and applies it to all subsequent inputs without clipping.

- **TEP** uses the first 500 normal rows and every tenth row of the first 480 rows per fault, starting at index 0. The normal training matrix may also be stored as 52 × 500. Supply 800 fault test rows or 960 rows with a 160-row prefix to discard. The normal test file needs at least 800 rows.
- **MFF** uses the first 200 normal rows and every fiftieth row of the first 500 rows per fault, starting at index 0. The loader takes the first 800 test rows per class.

Check the files before training. `--data-dir` points directly to the directory containing `d00.txt` and the other class files.

```bash
python train.py --dataset TEP --check-data
python train.py --dataset MFF --data-dir datasets/MFF --check-data
```

## Train and evaluate

```bash
python train.py --dataset TEP --seeds 66
python train.py --dataset MFF --seeds 66
```

Omit `--seeds` to use all five seeds in `config.py`. The default schedule has five sessions and 500 epochs per session. Evaluation covers every class seen so far. The script averages overall accuracy across sessions within each run, then across seeds. Use `--out` to save a local JSON report.

```bash
python train.py --dataset TEP --sessions 3 --variant no_camc --seeds 66
python train.py --dataset MFF --variant no_dda --seeds 66
python train.py --dataset TEP --variant replay_pass --seeds 66
```

Use `--order-seed` to permute fault IDs while keeping class 0 first, or `--shot-seed` to sample the same number of fault rows randomly. `--noise` accepts one or more Gaussian noise levels for the final test session.

## Source files

| File | Purpose |
| --- | --- |
| `train.py` | Command-line entry point and data validation |
| `config.py` | Session schedules, random seeds, hyperparameters and variant definitions |
| `data.py` | Class selection, row sampling, label mapping and scaling |
| `model.py` | Feature extractor, disentangling branches, reconstruction and classifier expansion |
| `replay.py` | Class statistics, covariance shrinkage and replay sampling |
| `training.py` | Losses, session updates and evaluation |

`dgrn` uses covariance-based input replay and network-only prediction by default. `feat_cov` freezes the extractor after the base session and replays features. Only `replay_sample` keeps raw rows in replay memory. `replay_pass` and `pass_full` implement the shared-radius sampling rule from PASS. The latter also disables disentanglement losses and class-aware weighting. Neither variant implements the PASS self-supervision objective.
