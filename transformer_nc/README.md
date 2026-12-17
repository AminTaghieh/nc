# transformer_nc: code

Scripts to train Transformers (and the course starter CNN) into the terminal phase of training, and
to measure neural collapse at the last layer and at every intermediate layer.
Each formula is documented in the docstring of the function that computes it (`nc_metrics.py`).

## Run

All commands are run from this folder. The data are expected in `../data` (see the top-level README).
To use another location, change `Data: data-root` in the `config.yaml` files.

```bash
python test_metrics.py                        # 1. Check the math (8 tests, about 5 s)
python train.py   -p runs/vit_cifar10         # 2. Train one experiment
python measure.py -p runs/vit_cifar10         # 3. Measure every checkpoint
python block_updates.py -p runs/vit_cifar10   # 4. Attention vs MLP updates of every block
python make_figures.py                        # 5. Figures (per run and comparisons)
python summarize.py                           # 6. Table of final numbers
bash run_all.sh                               # Or: steps 2-3 for all six runs (two GPUs)
```

Choose a GPU with `CUDA_VISIBLE_DEVICES=0 python train.py ...`
(PowerShell: `$env:CUDA_VISIBLE_DEVICES=0; python train.py ...`).

## Files

| File | What it does |
|---|---|
| `nc_data.py` | Loads CIFAR-10 and AG News as plain tensors (`X[idx]` is a mini-batch). |
| `nc_models.py` | The Transformer; `model(x, keep=True)` also returns every token matrix and attention matrix. |
| `train.py` | The training loop (same structure as the starter `main.py`). |
| `nc_metrics.py` | One function per formula: NC1–NC4, token variance split, ranks, and entropy. |
| `measure.py` | Runs all metrics on every checkpoint and writes CSV files. |
| `block_updates.py` | Variance split of the attention update and the MLP update of every block. |
| `make_figures.py` | All result figures. |
| `make_data_figures.py` | Data figures (sample images, patches, and text lengths), the learning-rate schedule, and the training curves of all runs. |
| `summarize.py` | Table of final numbers (`figures/summary.csv` and `figures/summary_table.tex`). |
| `test_metrics.py` | Unit tests of the metrics. |
| `run_all.sh` | Trains and measures the six experiments. |

## One folder per experiment

`runs/<name>/config.yaml` has the same sections as the starter configuration (`Data`, `Model`,
`Optimizer`, and `Logging`), plus `Measure`. After training and measuring, the folder contains:

```
config.yaml                       Settings
log.txt                           Everything that was printed
history.csv                       Loss, accuracy, and learning rate of every epoch
models/<epoch>.pt                 Checkpoints at Logging: log-epochs (0 = initialisation; only final.pt is in the repository)
measurements/last_layer.csv       NC1–NC4 per checkpoint (full training set)
measurements/layers.csv           Per (checkpoint, layer): NC1, NCC accuracy, variance split, ranks, and entropy
measurements/attention_heads.csv  Per (checkpoint, layer, head): attention rank
measurements/block_updates.csv    Per (block, update): variance split, written by block_updates.py
measurements/viz_<epoch>.pt       Data for the 2-D projection and attention figures
figures/*.png, *.pdf              Figures of this run
```

To try a new idea (another depth, learning rate, ...), copy a folder, edit its `config.yaml`, and run
steps 2-5 for it. Most keys are commented in `runs/vit_cifar10/config.yaml`.

## Reading the scripts

The scripts are split into cells with `# %%`, which can be run one at a time in VS Code or Jupyter.
Tensor shapes are written in the comments, for example `# B x T x d`, where B = batch size,
T = number of tokens, d = token dimension, H = heads, L = depth, and C = classes.
