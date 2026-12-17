# DGRN

PyTorch implementation of the Disentangled Generative Replay Network for few-shot class-incremental fault diagnosis on TEP and MFF.

Use Python 3.11 and [PyTorch 2.8](https://pytorch.org/get-started/previous-versions/#v280). A CUDA GPU is recommended. Run from the repository root.

```bash
python -m pip install numpy==2.3.5 torch==2.8.0
python reproduce.py                 # DGRN main experiment, both datasets, five seeds
python reproduce.py --suite paper   # DGRN rows of Tables 2-5, controls, noise and class order
python reproduce.py --suite all     # Also run the remaining ablations and sensitivity sweeps
```

The runner downloads the [reference matrices](https://github.com/Alisa668899/SCLIFD_TII/tree/d0940219b73a839f88b0afeaf884ac9fc5e84e5e/datasets) into `datasets/` and checks their SHA-256 hashes. To prepare data separately, run `python prepare_data.py`.

Each run trains for 500 epochs per session. The paper uses network-only prediction and averages session accuracy within each seed before averaging across seeds. GPU runs can vary. The twelve external methods in Table 2 require their original implementations.

Add `--dry-run` to list jobs or `--dataset TEP` to select one dataset. Repeat a command to skip completed runs. Local JSON files and CSV tables go to `outputs/`. For a single run, use `python train.py --dataset TEP --seeds 66` after preparing the data.
