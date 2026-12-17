"""
make_figures.py  --  turn the CSV files of measure.py into pictures.

    python make_figures.py                 (all runs that have measurements)

Per run  ->  runs/<run>/figures/*.png and *.pdf
Comparisons between runs  ->  figures/*.png and *.pdf
"""
# %% 0. Imports and style
import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
MAGENTA, GREEN, VIOLET, RED = '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
RAMP = ['#b6d5f8', '#6aabf1', '#257de0', '#1757ac', '#0e3d7e']          # ordinal blue ramp (epochs)
SEQ = LinearSegmentedColormap.from_list('seq', ['#f4f8fd', '#cce3fd', '#84b9f3', '#338ced',
                                                '#2370cd', '#1757ac', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div', ['#1757ac', '#84b9f3', '#efefef', '#f39a9a', '#c22f30'])

plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'lines.linewidth': 2, 'lines.markersize': 5, 'legend.frameon': False,
                     'figure.dpi': 100, 'savefig.bbox': 'tight'})

RUNS = {'vit_cifar10': 'ViT / CIFAR-10',
        'vit_cifar10_wd0': 'ViT / CIFAR-10, no weight decay',
        'vit_cifar10_mse': 'ViT / CIFAR-10, MSE loss',
        'text_agnews': 'Text transformer / AG News',
        'text_agnews_wd0': 'Text transformer / AG News, no weight decay',
        'cnn_cifar10': 'Starter CNN / CIFAR-10'}


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, name + '.png'), dpi=200)
    fig.savefig(os.path.join(folder, name + '.pdf'))
    plt.close(fig)


def load_run(run):
    folder = os.path.join('runs', run)
    meas = os.path.join(folder, 'measurements')
    if not os.path.exists(os.path.join(meas, 'last_layer.csv')):
        return None
    r = {'name': run, 'title': RUNS.get(run, run), 'folder': folder,
         'history': pd.read_csv(os.path.join(folder, 'history.csv')),
         'last': pd.read_csv(os.path.join(meas, 'last_layer.csv')),
         'layers': pd.read_csv(os.path.join(meas, 'layers.csv'))}
    heads = os.path.join(meas, 'attention_heads.csv')
    r['heads'] = pd.read_csv(heads) if os.path.exists(heads) else None
    r['epochs'] = list(r['last']['epoch'])
    r['final'] = r['epochs'][-1]
    return r


def load_viz(r, epoch):
    return torch.load(os.path.join(r['folder'], 'measurements', 'viz_%d.pt' % epoch), weights_only=False)


def pick_epochs(epochs, wanted=(0, 10, 66, 200)):
    return [e for e in wanted if e in epochs] or [epochs[-1]]


def decay_lines(ax, r):
    for e in [66, 133]:
        if r['final'] >= e:
            ax.axvline(e, color=INK2, lw=0.8, ls=':')


# %% 1. Training curves
def fig_training(r):
    h = r['history']
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ax[0].plot(h['epoch'], h['train_loss'], color=BLUE, label='train')
    ax[0].plot(h['epoch'], h['test_loss'], color=ORANGE, label='test')
    ax[0].set_yscale('log'); ax[0].set_title('Loss'); ax[0].set_xlabel('epoch')
    ax[1].plot(h['epoch'], 100 * h['train_accuracy'], color=BLUE, label='train')
    ax[1].plot(h['epoch'], 100 * h['test_accuracy'], color=ORANGE, label='test')
    ax[1].set_title('Accuracy (%)'); ax[1].set_xlabel('epoch')
    for a in ax:
        decay_lines(a, r); a.legend()
    fig.suptitle(r['title'] + ': training (dotted lines = learning-rate decay)', fontsize=12)
    fig.tight_layout()
    save(fig, os.path.join(r['folder'], 'figures'), 'training')


# %% 2. NC1-NC4 of the last layer versus epoch
def fig_nc_last(r):
    d = r['last']
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.6))
    ax = ax.ravel()
    ax[0].plot(d['epoch'], d['Sw_invSb'], 'o-', color=BLUE)
    ax[0].set_yscale('log'); ax[0].set_title(r'NC1:  tr$(\Sigma_W \Sigma_B^{+})$')
    ax[1].plot(d['epoch'], d['norm_M_CoV'], 'o-', color=BLUE, label='class means')
    ax[1].plot(d['epoch'], d['norm_W_CoV'], 's-', color=ORANGE, label='classifier rows')
    ax[1].set_title('NC2 equinorm: std/mean of norms'); ax[1].legend()
    ax[2].plot(d['epoch'], d['cos_M'], 'o-', color=BLUE, label='class means')
    ax[2].plot(d['epoch'], d['cos_W'], 's-', color=ORANGE, label='classifier rows')
    ax[2].set_title(r'NC2 equiangular: avg $|\cos + \frac{1}{C-1}|$'); ax[2].legend()
    ax[3].plot(d['epoch'], d['W_M_dist'], 'o-', color=BLUE)
    ax[3].set_yscale('log'); ax[3].set_title(r'NC3: $\| W^T/\|W\|_F - M/\|M\|_F \|_F^2$')
    floor = 1e-5
    ax[4].plot(d['epoch'], np.maximum(d['NCC_mismatch'], floor), 'o-', color=BLUE)
    ax[4].set_yscale('log'); ax[4].set_title('NC4: network vs nearest-class-center\n(fraction of disagreements; 0 drawn at 1e-5)')
    ax[5].plot(d['epoch'], 100 * d['accuracy'], 'o-', color=BLUE, label='train')
    ax[5].plot(d['epoch'], 100 * d['test_accuracy'], 's-', color=ORANGE, label='test')
    ax[5].set_title('Accuracy (%)'); ax[5].legend()
    for a in ax:
        a.set_xlabel('epoch'); decay_lines(a, r)
    fig.suptitle(r['title'] + ': neural collapse of the last layer (classifier input)', fontsize=13)
    fig.tight_layout()
    save(fig, os.path.join(r['folder'], 'figures'), 'nc_last_layer')


# %% 3. Layer-wise picture
def fig_layers(r):
    L = r['layers']
    is_cnn = 'frac_within_seq' not in L.columns
    eps = pick_epochs(r['epochs'], (0, 10, 66, r['final']))
    colors = RAMP[-len(eps):] if len(eps) <= len(RAMP) else RAMP
    nrow = 1 if is_cnn else 2
    fig, ax = plt.subplots(nrow, 3, figsize=(13, 3.6 * nrow))
    ax = np.atleast_2d(ax)

    for e, c in zip(eps, colors):
        s = L[L['epoch'] == e]
        ax[0, 0].plot(s['layer'], s['NC1'], 'o-', color=c, label='epoch %d' % e)
        ax[0, 1].plot(s['layer'], 100 * s['ncc_test_acc'], 'o-', color=c, label='epoch %d' % e)
    ax[0, 0].set_yscale('log'); ax[0, 0].set_title('NC1 of every layer (sequence features)')
    ax[0, 1].set_title('Nearest-class-center TEST accuracy (%)')
    ax[0, 0].legend(loc='best')     # the same epoch colours are used in every panel

    s = L[L['epoch'] == r['final']]
    if is_cnn:
        ax[0, 2].plot(s['layer'], 100 * s['ncc_train_acc'], 'o-', color=BLUE, label='train')
        ax[0, 2].plot(s['layer'], 100 * s['ncc_test_acc'], 's-', color=ORANGE, label='test')
        ax[0, 2].set_title('NCC accuracy at epoch %d (%%)' % r['final']); ax[0, 2].legend()
    else:
        layers = s['layer'].values
        b, wc, ws = s['frac_between'].values, s['frac_within_class'].values, s['frac_within_seq'].values
        ax[0, 2].bar(layers, 100 * b, color=BLUE, label='between classes', edgecolor='white', lw=1)
        ax[0, 2].bar(layers, 100 * wc, bottom=100 * b, color=ORANGE, label='within class (across sequences)',
                     edgecolor='white', lw=1)
        ax[0, 2].bar(layers, 100 * ws, bottom=100 * (b + wc), color=AQUA, label='within sequence',
                     edgecolor='white', lw=1)
        ax[0, 2].set_ylim(0, 100); ax[0, 2].set_title('Token variance split at epoch %d (%%)' % r['final'])
        ax[0, 2].grid(axis='x', visible=False); ax[0, 2].set_axisbelow(True)
        ax[0, 2].legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2)

        for e, c in zip(eps, colors):
            s2 = L[(L['epoch'] == e) & (L['layer'] >= 1)]
            ax[1, 0].plot(s2['layer'], s2['attn_mean_rank'], 'o-', color=c, label='epoch %d' % e)
            ax[1, 1].plot(s2['layer'], s2['attn_entropy'], 'o-', color=c, label='epoch %d' % e)
            s3 = L[L['epoch'] == e]
            ax[1, 2].plot(s3['layer'], s3['token_cos'], 'o-', color=c, label='epoch %d' % e)
        ax[1, 0].set_title('Attention rank $k_{0.9}$ (mean over heads)')
        ax[1, 1].set_title('Attention entropy (1 = uniform, 0 = one-hot)')
        ax[1, 2].set_title('Cosine similarity of tokens in a sequence')
    for a in ax.ravel():
        a.set_xlabel('layer  (0 = embedding)')
    fig.suptitle(r['title'] + ': what happens inside the network (colour = epoch, see first panel)', fontsize=13)
    fig.tight_layout()
    save(fig, os.path.join(r['folder'], 'figures'), 'layers')


# %% 4. Heat maps: layer x epoch
def fig_heatmaps(r):
    L = r['layers']
    is_cnn = 'frac_within_seq' not in L.columns
    items = [('NC1', r'$\log_{10}$ NC1', True)]
    if not is_cnn:
        items += [('frac_within_seq', 'within-sequence variance fraction', False),
                  ('attn_mean_rank', 'attention rank (mean over heads)', False)]
    fig, ax = plt.subplots(1, len(items), figsize=(4.6 * len(items), 3.8))
    ax = np.atleast_1d(ax)
    for a, (col, title, logit) in zip(ax, items):
        P = L.pivot(index='layer', columns='epoch', values=col).dropna(how='all')
        Z = np.log10(P.values) if logit else P.values
        im = a.imshow(Z, aspect='auto', cmap=SEQ if not logit else SEQ.reversed(), origin='lower')
        a.set_xticks(range(len(P.columns))); a.set_xticklabels(P.columns, rotation=90, fontsize=8)
        a.set_yticks(range(len(P.index))); a.set_yticklabels(P.index)
        a.set_xlabel('epoch'); a.set_ylabel('layer'); a.set_title(title); a.grid(False)
        fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle(r['title'] + ': evolution over training', fontsize=13)
    fig.tight_layout()
    save(fig, os.path.join(r['folder'], 'figures'), 'heatmaps')


# %% 5. 2-D pictures of collapse (3 classes, plane of their class means)
def fig_projection(r, class_names):
    eps = pick_epochs(r['epochs'], (0, 10, 66, r['final']))
    v0 = load_viz(r, eps[0])
    n_layers = len(v0['layer_proj'])
    if n_layers > 5:
        cols = sorted(set([0, n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1]))
    else:
        cols = list(range(n_layers))
    first_layer = 0 if 'frac_within_seq' in r['layers'].columns else 1
    fig, ax = plt.subplots(len(eps), len(cols) + 1, figsize=(2.3 * (len(cols) + 1), 2.3 * len(eps)))
    ax = np.atleast_2d(ax)
    colors = [BLUE, ORANGE, AQUA]
    for i, e in enumerate(eps):
        v = load_viz(r, e)
        panels = [v['layer_proj'][l] for l in cols] + [v['last_proj']]
        names = ['layer %d' % (l + first_layer) for l in cols] + ['classifier input']
        for j, (P, lab) in enumerate(panels):
            a = ax[i, j]
            for k, c in enumerate(torch.unique(lab).tolist()):
                pts = P[lab == c]
                a.scatter(pts[:, 0], pts[:, 1], s=4, color=colors[k % 3], alpha=0.5, lw=0,
                          label=class_names[c] if (i == 0 and j == 0) else None)
            a.set_xlim(-2.5, 2.5); a.set_ylim(-2.5, 2.5); a.set_aspect('equal')
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for sp in a.spines.values():
                sp.set_visible(True); sp.set_color(GRID)
            if i == 0:
                a.set_title(names[j], fontsize=10)
            if j == 0:
                a.set_ylabel('epoch %d' % e)
    fig.legend(loc='lower center', ncol=3, markerscale=4, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(r['title'] + ': features of 3 classes, projected on the plane of their means', fontsize=12)
    fig.tight_layout()
    save(fig, os.path.join(r['folder'], 'figures'), 'projection')


# %% 6. Cosines between class means (simplex ETF check)
def fig_cosines(r):
    v0, v1 = load_viz(r, r['epochs'][0]), load_viz(r, r['final'])
    C = v0['last_cos'].shape[0]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, v, e in zip(ax, [v0, v1], [r['epochs'][0], r['final']]):
        im = a.imshow(v['last_cos'].numpy(), cmap=DIV, vmin=-1, vmax=1)
        a.grid(False)
        a.set_xticks(range(C)); a.set_yticks(range(C))
        off = v['last_cos'].numpy()[~np.eye(C, dtype=bool)]
        a.set_title('epoch %d\noff-diagonal: mean %.3f, std %.3f' % (e, off.mean(), off.std()), fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.suptitle(r['title'] + r': $\cos(\mu_c-\mu_G,\ \mu_{c\prime}-\mu_G)$ of the last layer'
                 + '  (ideal: %.3f off the diagonal)' % (-1 / (C - 1)), fontsize=12)
    save(fig, os.path.join(r['folder'], 'figures'), 'class_mean_cosines')


# %% 7. Example attention maps
def fig_attention(r):
    v = load_viz(r, r['final'])
    A_list = v.get('attn_example', [])          # the CNN has no attention
    if not A_list:
        return
    T = v['example_length']
    L = len(A_list)
    layers = sorted(set([0, L // 2, L - 1]))
    H = A_list[0].shape[0]
    heads = list(range(min(4, H)))
    fig, ax = plt.subplots(len(layers), len(heads), figsize=(2.6 * len(heads), 2.6 * len(layers)))
    for i, l in enumerate(layers):
        for j, h in enumerate(heads):
            a = ax[i, j]
            a.imshow(A_list[l][h, :T, :T].numpy(), cmap=SEQ, vmin=0)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
            if i == 0:
                a.set_title('head %d' % (h + 1), fontsize=10)
            if j == 0:
                a.set_ylabel('layer %d' % (l + 1))
    fig.suptitle(r['title'] + ': attention matrices of one input, epoch %d\n(row = query token, column = key token)'
                 % r['final'], fontsize=11)
    fig.tight_layout()
    save(fig, os.path.join(r['folder'], 'figures'), 'attention_maps')


# %% 8. Stable rank of the weights
def fig_weights(r):
    L = r['layers']
    if 'srank_W1' not in L.columns:
        return
    e0, e1 = r['epochs'][0], r['final']
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, c in zip(['Wq', 'Wk', 'Wv', 'Wo'], [BLUE, ORANGE, AQUA, VIOLET]):
        for e, ls in [(e0, ':'), (e1, '-')]:
            s = L[(L['epoch'] == e) & (L['layer'] >= 1)]
            ax[0].plot(s['layer'], s['srank_' + name], ls, color=c, marker='o',
                       label=('$W_%s$' % name[1]) if e == e1 else None)
    for name, c in zip(['W1', 'W2'], [BLUE, ORANGE]):
        for e, ls in [(e0, ':'), (e1, '-')]:
            s = L[(L['epoch'] == e) & (L['layer'] >= 1)]
            ax[1].plot(s['layer'], s['srank_' + name], ls, color=c, marker='o',
                       label=('$W_%s$' % name[1]) if e == e1 else None)
    ax[0].set_title('Attention weights: stable rank'); ax[1].set_title('MLP weights: stable rank')
    for a in ax:
        a.set_xlabel('layer'); a.legend(); a.set_yscale('log')
    fig.suptitle(r['title'] + ': dotted = epoch %d, solid = epoch %d' % (e0, e1), fontsize=12)
    fig.tight_layout()
    save(fig, os.path.join(r['folder'], 'figures'), 'weight_stable_rank')


# %% 8b. Variance split in absolute numbers (not fractions)
def fig_variance_absolute(r):
    L = r['layers']
    if 'frac_within_seq' not in L.columns:
        return
    s = L[L['epoch'] == r['final']]
    fig, ax = plt.subplots(1, 1, figsize=(6, 3.8))
    for col, c, lab in [('frac_between', BLUE, 'between classes'),
                        ('frac_within_class', ORANGE, 'within class (across sequences)'),
                        ('frac_within_seq', AQUA, 'within sequence (across tokens)')]:
        ax.plot(s['layer'], s[col] * s['total_var'], 'o-', color=c, label=lab)
    ax.set_yscale('log'); ax.set_xlabel('layer  (0 = embedding)')
    ax.set_ylabel('variance (sum over d coordinates)')
    ax.legend(fontsize=9)
    ax.set_title(r['title'] + ': token variance, absolute values, epoch %d' % r['final'], fontsize=11)
    fig.tight_layout()
    save(fig, os.path.join(r['folder'], 'figures'), 'variance_absolute')


# %% 9b. Inside the network with and without weight decay (final epoch)
def fig_compare_inside(runs, a_name, b_name, name, title):
    if a_name not in runs or b_name not in runs:
        return
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for n, c, ls, lab in [(a_name, BLUE, '-', 'weight decay 0.1'), (b_name, ORANGE, '--', 'no weight decay')]:
        r = runs[n]
        s = r['layers'][r['layers']['epoch'] == r['final']]
        s1 = s[s['layer'] >= 1]
        ax[0].plot(s['layer'], s['total_var'], ls, color=c, marker='o', label=lab)
        ax[1].plot(s1['layer'], s1['attn_entropy'], ls, color=c, marker='o', label=lab)
        ax[2].plot(s['layer'], 100 * s['ncc_test_acc'], ls, color=c, marker='o', label=lab)
    ax[0].set_yscale('log'); ax[0].set_title('Size of the residual stream (total variance)')
    ax[1].set_title('Attention entropy (1 = uniform, 0 = one-hot)'); ax[1].set_ylim(-0.03, 1.03)
    ax[2].set_title('Nearest-class-center TEST accuracy (%)')
    for a in ax:
        a.set_xlabel('layer  (0 = embedding)')
    ax[2].legend(fontsize=9)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    save(fig, 'figures', name)


# %% 9c. Attention over training, averaged over the blocks, for several runs
def fig_attention_dynamics(runs, items, name, title):
    # items = list of (run_name, label, color, linestyle)
    have = [(runs[n],) + tuple(rest) for n, *rest in items if n in runs]
    if len(have) < 1 or 'attn_mean_rank' not in have[0][0]['layers'].columns:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for r, label, c, ls in have:
        L = r['layers'][r['layers']['layer'] >= 1]
        g = L.groupby('epoch')[['attn_mean_rank', 'attn_entropy']].mean()
        ax[0].plot(g.index, g['attn_mean_rank'], ls, color=c, marker='o', label=label)
        ax[1].plot(g.index, g['attn_entropy'], ls, color=c, marker='o', label=label)
    ax[0].set_title('Attention rank $k_{0.9}$ (mean over heads and blocks)')
    ax[1].set_title('Attention entropy (mean over blocks)'); ax[1].set_ylim(0, 1.03)
    for a in ax:
        a.set_xlabel('epoch')
        for e in [66, 133]:
            a.axvline(e, color=INK2, lw=0.8, ls=':')
    # one legend for both panels, in a row below them, so that it never covers a curve
    handles, labels = ax[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, 'figures', name)


# %% 9. Comparisons between runs
def fig_compare(runs, pairs, name, title):
    # pairs = list of (run_name, label, color, linestyle)
    have = [(runs[p[0]],) + p[1:] for p in pairs if p[0] in runs]
    if len(have) < 2:
        return
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.5))
    for r, label, c, ls in have:
        d = r['last']
        ax[0].plot(d['epoch'], d['Sw_invSb'], ls, color=c, marker='o', label=label)
        ax[1].plot(d['epoch'], d['cos_M'], ls, color=c, marker='o', label=label)
        ax[2].plot(d['epoch'], d['W_M_dist'], ls, color=c, marker='o', label=label)
        ax[3].plot(d['epoch'], 100 * d['test_accuracy'], ls, color=c, marker='o', label=label)
    ax[0].set_yscale('log'); ax[0].set_title('NC1')
    ax[1].set_yscale('log'); ax[1].set_title('NC2 (equiangular, class means)')
    ax[2].set_yscale('log'); ax[2].set_title('NC3 (self-duality)')
    ax[3].set_title('Test accuracy (%)')
    for a in ax:
        a.set_xlabel('epoch')
    ax[0].legend(fontsize=9)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    save(fig, 'figures', name)


def fig_compare_depth(runs):
    have = [(n, c) for n, c in [('cnn_cifar10', ORANGE), ('vit_cifar10', BLUE), ('text_agnews', AQUA)] if n in runs]
    if not have:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for n, c in have:
        r = runs[n]
        s = r['layers'][r['layers']['epoch'] == r['final']]
        depth = s['layer'] / s['layer'].max()
        ax[0].plot(depth, s['NC1'] / s['NC1'].iloc[0], 'o-', color=c, label=r['title'])
        ax[1].plot(depth, 100 * s['ncc_test_acc'], 'o-', color=c, label=r['title'])
    ax[0].set_yscale('log'); ax[0].set_title('NC1 relative to the first measured layer')
    ax[1].set_title('Nearest-class-center TEST accuracy (%)')
    for a in ax:
        a.set_xlabel('relative depth  (layer / last layer)')
    ax[0].legend(fontsize=9)
    fig.suptitle('Intermediate collapse: CNN vs transformers (final epoch)', fontsize=13)
    fig.tight_layout()
    save(fig, 'figures', 'compare_depth')


# %% 10. Main program
if __name__ == '__main__':
    names = {'cifar': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
             'agnews': ['World', 'Sports', 'Business', 'Sci/Tech']}
    runs = {}
    for run in RUNS:
        r = load_run(run)
        if r is None:
            print('skip', run, '(no measurements yet)')
            continue
        runs[run] = r
        class_names = names['agnews'] if 'agnews' in run else names['cifar']
        print('figures for', run)
        fig_training(r)
        fig_nc_last(r)
        fig_layers(r)
        fig_heatmaps(r)
        fig_projection(r, class_names)
        fig_cosines(r)
        fig_attention(r)
        fig_weights(r)
        fig_variance_absolute(r)

    fig_compare(runs, [('vit_cifar10', 'weight decay 0.1', BLUE, '-'),
                       ('vit_cifar10_wd0', 'no weight decay', ORANGE, '--')],
                'compare_weight_decay_vit', 'ViT / CIFAR-10: is weight decay necessary?')
    fig_compare(runs, [('text_agnews', 'weight decay 0.1', BLUE, '-'),
                       ('text_agnews_wd0', 'no weight decay', ORANGE, '--')],
                'compare_weight_decay_text', 'Text transformer / AG News: is weight decay necessary?')
    fig_compare(runs, [('vit_cifar10', 'cross-entropy', BLUE, '-'),
                       ('vit_cifar10_mse', 'MSE', ORANGE, '--')],
                'compare_loss_vit', 'ViT / CIFAR-10: cross-entropy vs MSE loss')
    fig_compare_depth(runs)
    fig_compare_inside(runs, 'vit_cifar10', 'vit_cifar10_wd0', 'compare_inside_wd_vit',
                       'ViT / CIFAR-10 at epoch 200: inside the network with and without weight decay')
    fig_compare_inside(runs, 'text_agnews', 'text_agnews_wd0', 'compare_inside_wd_text',
                       'Text transformer / AG News at epoch 200: inside the network with and without weight decay')
    fig_attention_dynamics(runs, [('vit_cifar10', 'ViT, wd 0.1, CE', BLUE, '-'),
                                  ('vit_cifar10_wd0', 'ViT, no wd, CE', ORANGE, '--'),
                                  ('vit_cifar10_mse', 'ViT, wd 0.1, MSE', AQUA, '-.'),
                                  ('text_agnews', 'Text, wd 0.1, CE', VIOLET, '-'),
                                  ('text_agnews_wd0', 'Text, no wd, CE', MAGENTA, '--')],
                           'compare_attention_dynamics', 'Attention over training: born collapsed, sharpened, then re-diffused')
    print('done')
