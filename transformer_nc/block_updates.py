"""
block_updates.py  --  WHO writes the class information: attention or MLP?

Every pre-LN block does two additive updates to the residual stream:

    Y      = X + DeltaA        DeltaA = attention output  = Attn(LN1(X))
    X_new  = Y + DeltaM        DeltaM = MLP output        = W2 gelu(W1 LN2(Y))

For each block and each update, the three-way variance split
(between classes / within class / within sequence) is computed in ABSOLUTE numbers.
If the attention matrix has rank 1 (all rows equal), then DeltaA is the same
vector for every token of a sequence, so its within-sequence variance is 0.

    python block_updates.py -p runs/vit_cifar10            (uses the final checkpoint)
    python block_updates.py -p runs/vit_cifar10 -e 100     (another epoch)

Writes  measurements/block_updates.csv  and  figures/block_updates.png/.pdf
"""
# %% 1. Imports
import os
import argparse
import yaml
import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nc_data import load_dataset, balanced_subset
from nc_models import build_model
from nc_metrics import new_anova_accumulator, anova_accumulate, anova_finish
from make_figures import BLUE, ORANGE, save


# %% 2. Variance split in absolute numbers
def absolute_split(acc):
    out = anova_finish(acc)
    V = out['total_var']
    return {'total': V, 'between': V * out['frac_between'],
            'within_class': V * out['frac_within_class'], 'within_seq': V * out['frac_within_seq']}


# %% 3. Main program
parser = argparse.ArgumentParser(description='Variance of the attention and MLP updates of every block')
parser.add_argument('-p', '--path', default='.', type=str, help='Folder containing config.yaml')
parser.add_argument('-e', '--epoch', default=-1, type=int, help='checkpoint epoch (-1 = final)')

if __name__ == '__main__':
    args = parser.parse_args()
    with open(os.path.join(args.path, 'config.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    data_config, model_config, meas_config = config['Data'], config['Model'], config['Measure']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    C = model_config['num-classes']

    Xtr, Ytr, Xte, Yte, info = load_dataset(data_config)
    idx = balanced_subset(Ytr, meas_config['per-class'])      # same subset as measure.py
    X_all, Y_all = Xtr[idx], Ytr[idx]

    name = 'final.pt' if args.epoch < 0 else '%d.pt' % args.epoch
    model = build_model(model_config, info)
    ckpt = torch.load(os.path.join(args.path, 'models', name), map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device).eval()
    L = model.depth

    # one accumulator per (block, quantity)
    quantities = ['input', 'attn_update', 'mlp_update', 'output']
    acc = {(l, q): new_anova_accumulator(C, model.classifier.in_features, device)
           for l in range(1, L + 1) for q in quantities}

    batch = 250
    with torch.no_grad():
        for start in range(0, len(Y_all), batch):
            x = X_all[start:start + batch].to(device)
            y = Y_all[start:start + batch].to(device)
            X, mask = model.embed(x)
            for l, block in enumerate(model.blocks, start=1):
                dA, _ = block.attn(block.ln1(X), mask)                 # B x T x d
                Y = X + dA
                dM = block.fc2(F.gelu(block.fc1(block.ln2(Y))))        # B x T x d
                X_new = Y + dM
                for q, Z in zip(quantities, [X, dA, dM, X_new]):
                    anova_accumulate(acc[(l, q)], Z, mask, y, C)
                X = X_new

    rows = []
    for l in range(1, L + 1):
        for q in quantities:
            r = absolute_split(acc[(l, q)])
            r.update({'layer': l, 'quantity': q})
            rows.append(r)
    df = pd.DataFrame(rows)[['layer', 'quantity', 'total', 'between', 'within_class', 'within_seq']]
    out_file = os.path.join(args.path, 'measurements', 'block_updates.csv')
    df.to_csv(out_file, index=False)
    pd.set_option('display.width', 200)
    print(df.round(3).to_string(index=False))
    print('saved', out_file)

    # %% 4. Figure: between-class and within-sequence variance of the two updates
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, col, title in [(ax[0], 'between', 'Between-class variance of the update'),
                          (ax[1], 'within_seq', 'Within-sequence variance of the update')]:
        for q, c, lab in [('attn_update', BLUE, 'attention update $\\Delta_A$'),
                          ('mlp_update', ORANGE, 'MLP update $\\Delta_M$')]:
            s = df[df['quantity'] == q]
            a.plot(s['layer'], s[col], 'o-', color=c, label=lab)
        a.set_yscale('log'); a.set_xlabel('block'); a.set_title(title)
    ax[0].legend(fontsize=9)
    run_name = os.path.basename(os.path.normpath(args.path))
    fig.suptitle('%s: what each block writes into the residual stream (epoch %d)' % (run_name, ckpt['epoch']),
                 fontsize=12)
    fig.tight_layout()
    save(fig, os.path.join(args.path, 'figures'), 'block_updates')
