# Neural Collapse in Transformers

Code, measurements, and figures for the project **"Neural Collapse in Transformers: From the Last Layer to Blocks, Tokens, and Attention"**.

A Vision Transformer (ViT) is trained on CIFAR-10 and a text Transformer on AG News, each for 200 epochs. Each run is measured at 17 checkpoints:

- The four neural collapse (NC) properties at the last layer.
- Within-class variability and nearest-class-mean (NCC) accuracy after every block.
- An exact three-way split of the token variance.
- The rank and entropy of every attention matrix.

Ablations remove weight decay and replace cross-entropy with MSE. A small CNN from the course starter code serves as a reference.

## Main results

Final epoch, last layer, full training set. All NC measures are 0 under exact collapse.

| Run | Train acc. | Test acc. | NC1 | NC2 (norm) | NC2 (angle) | NC3 | NC4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViT, weight decay 0.1, CE | 100.00% | 77.14% | 0.517 | 0.008 | 0.050 | 0.097 | 0.0000 |
| ViT, no weight decay, CE | 87.00% | 72.03% | 22.1 | 0.188 | 0.439 | 0.532 | 0.2196 |
| ViT, weight decay 0.1, MSE | 99.82% | 64.26% | 0.0483 | 0.048 | 0.023 | 0.281 | 0.0000 |
| Text, weight decay 0.1, CE | 99.98% | 90.42% | 0.0399 | 0.132 | 0.109 | 0.362 | 0.0004 |
| Text, no weight decay, CE | 96.96% | 88.46% | 1.29 | 0.209 | 0.207 | 0.597 | 0.0371 |
| CNN (starter), weight decay 5e-4, CE | 100.00% | 73.22% | 6.37 | 0.165 | 0.242 | 0.389 | 0.0285 |

- **NC at the last layer.** The ViT shows all four NC properties: NC1 falls from 1238 to 0.52, and NC4 is exactly 0 from epoch 80. The text model shows NC1 and NC4, but NC2 and NC3 only partly.
- **NC through the blocks.** In the ViT, NC1 of the mean token decreases at every block, by a factor of 1.5–2 per block in blocks 3–7. In the text model, almost all of the collapse happens in the first block.
- **Attention.** Every head starts at rank one. Attention sharpens within 10 epochs and relaxes toward uniform in the terminal phase. In the text model, 7 of 8 blocks end with exactly uniform (rank-one) attention.
- **Tokens.** The apparent token collapse at the last ViT block is relative. A large class vector is added to all tokens, while the within-sequence variance does not shrink.
- **Weight decay.** Without weight decay, attention saturates (entropy ≈ 0), training stalls, and no collapse occurs.

<p align="center">
  <img src="transformer_nc/runs/vit_cifar10/figures/nc_last_layer.png" width="90%"><br>
  <em>ViT on CIFAR-10: NC1–NC4 and accuracy over training (dotted lines: learning-rate decays).</em>
</p>

<p align="center">
  <img src="transformer_nc/runs/vit_cifar10/figures/projection.png" width="90%"><br>
  <em>Three classes projected on the plane of their class means, by layer (columns) and epoch (rows).</em>
</p>

<p align="center">
  <img src="transformer_nc/figures/compare_attention_dynamics.png" width="80%"><br>
  <em>Attention rank and entropy over training, averaged over heads and blocks, for all Transformer runs.</em>
</p>

## Repository layout

```
transformer_nc/            Code
  nc_data.py               CIFAR-10 and AG News loaders, and the tokenizer
  nc_models.py             Transformer (ViT and text) and the starter CNN
  train.py                 Training loop
  nc_metrics.py            NC1–NC4, token variance split, ranks, and entropy
  measure.py               Measures every checkpoint and writes CSV files
  block_updates.py         Variance split of the attention and MLP updates of each block
  make_figures.py          All result figures
  make_data_figures.py     Data figures, learning-rate schedule, and training curves of all runs
  summarize.py             Table of final numbers
  test_metrics.py          Unit tests of the metrics
  run_all.sh               Trains and measures all six runs
  runs/<run>/              One folder per experiment (see below)
  figures/                 Comparisons between runs, and the summary table
main.py, model.py          Course starter code (unchanged)
requirements.txt           Python packages
```

Each `transformer_nc/runs/<run>/` folder contains:

- `config.yaml`: All settings.
- `log.txt`: Everything printed during training and measuring.
- `history.csv`: Loss and accuracy per epoch.
- `measurements/*.csv`: Every metric at every checkpoint and layer.
- `figures/`: The figures of this run.
- `models/final.pt`: The final checkpoint. The 16 intermediate checkpoints per run (3 GB in total) are not included.

The six runs are `vit_cifar10`, `vit_cifar10_wd0`, `vit_cifar10_mse`, `text_agnews`, `text_agnews_wd0`, and `cnn_cifar10`.

## Setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # PyTorch for your CUDA version
pip install -r requirements.txt
```

The datasets are not included. Download them into `data/` at the top of the repository:

```bash
mkdir -p data/cifar10 data/ag_news
curl -L -o data/cifar10/cifar-10-binary.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
tar -xzf data/cifar10/cifar-10-binary.tar.gz -C data/cifar10
B=https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv
for f in train.csv test.csv classes.txt; do curl -L -o data/ag_news/$f $B/$f; done
```

## Reproduce

Run all commands from `transformer_nc/`:

```bash
cd transformer_nc
python test_metrics.py                        # Unit tests (8 / 8 should pass)
python train.py   -p runs/vit_cifar10         # Train one run
python measure.py -p runs/vit_cifar10         # Measure its 17 checkpoints
python block_updates.py -p runs/vit_cifar10   # Attention vs MLP updates (final epoch)
python make_figures.py                        # All result figures
python make_data_figures.py                   # Data figures and training curves
python summarize.py                           # Table of final numbers
bash run_all.sh                               # Or: train and measure all six runs
```

All Transformer runs use seed 0, AdamW (peak learning rate 1e-3, 5 warm-up epochs, and a ×0.1 decay after epochs 66 and 133), batch size 128, 200 epochs, and no data augmentation. The CNN uses the starter recipe: SGD with learning rate 0.05, momentum 0.9, and weight decay 5e-4.

Run times on one NVIDIA RTX 4000 Ada (20 GB), with one run per GPU:

| Model | Training, 200 epochs |
|---|---:|
| ViT | About 70 min |
| Text Transformer | About 2.3 h |
| CNN | About 17 min |

Measuring the 17 checkpoints of a run takes a further few minutes (CNN) to about 30 minutes (ViT).

## Acknowledgements

`main.py` and `model.py` are the course starter code. `nc_models.py` uses its CNN (`NetSimpleConv`) unchanged as the reference model.
